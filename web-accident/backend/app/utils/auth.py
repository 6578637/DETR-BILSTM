from datetime import datetime, timedelta
from typing import Optional
from jose import JWTError, jwt
from passlib.context import CryptContext
from app.config import settings
from app.schemas.user import TokenData, UserRole

# Password hashing context
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Verify a plain password against a hashed password.
    """
    # bcrypt has a 72-byte limit, convert to bytes and truncate if needed
    password_bytes = plain_password.encode('utf-8')
    if len(password_bytes) > 72:
        password_bytes = password_bytes[:72]
    # Convert bytes back to string for passlib
    return pwd_context.verify(password_bytes.decode('utf-8'), hashed_password)


def get_password_hash(password: str) -> str:
    """
    Hash a password.
    Note: bcrypt has a 72-byte limit, so we truncate if necessary.
    """
    # bcrypt has a 72-byte limit, convert to bytes and truncate if needed
    password_bytes = password.encode('utf-8')
    if len(password_bytes) > 72:
        password_bytes = password_bytes[:72]
    # Convert bytes back to string for passlib
    return pwd_context.hash(password_bytes.decode('utf-8'))


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """
    Create a JWT access token.
    """
    to_encode = data.copy()
    
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)
    return encoded_jwt


def verify_token(token: str) -> Optional[TokenData]:
    """
    Verify a JWT token and return the token data.
    """
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        username: str = payload.get("sub")
        user_id: int = payload.get("user_id")
        role: str = payload.get("role")
        
        if username is None or user_id is None:
            return None
        
        # Convert role string to UserRole enum
        user_role = UserRole(role) if role else UserRole.USER
        
        return TokenData(username=username, user_id=user_id, role=user_role)
    except JWTError:
        return None


def create_user_token(user_id: int, username: str, role: UserRole = UserRole.USER) -> str:
    """
    Create a token for a user.
    """
    # Handle both enum and string role
    if isinstance(role, str):
        role_value = role
    else:
        role_value = role.value
    
    data = {
        "sub": username,
        "user_id": user_id,
        "role": role_value
    }
    return create_access_token(data)


def get_token_expiration() -> datetime:
    """
    Get the expiration time for a new token.
    """
    return datetime.utcnow() + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
