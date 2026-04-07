from typing import Optional
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session
from app.database.database import get_db
from app.utils.auth import verify_token
from app.schemas.user import TokenData, UserRole
from app.api.users import UserService

# HTTP Bearer security scheme
security = HTTPBearer()


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
) -> TokenData:
    """
    Get the current user from the JWT token.
    """
    token = credentials.credentials
    token_data = verify_token(token)
    
    if token_data is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    # Verify user still exists and is active
    user = UserService.get_user_by_id(db, token_data.user_id)
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or inactive",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    return token_data


def get_current_active_user(
    current_user: TokenData = Depends(get_current_user),
) -> TokenData:
    """
    Get the current active user.
    """
    # The user is already verified as active in get_current_user
    return current_user


def get_current_admin_user(
    current_user: TokenData = Depends(get_current_user),
) -> TokenData:
    """
    Get the current admin user.
    """
    if current_user.role != UserRole.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not enough permissions"
        )
    return current_user


def optional_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security, use_cache=False),
    db: Session = Depends(get_db)
) -> Optional[TokenData]:
    """
    Get the current user if authenticated, otherwise return None.
    """
    if credentials is None:
        return None
    
    try:
        token = credentials.credentials
        token_data = verify_token(token)
        
        if token_data is None:
            return None
        
        # Verify user still exists and is active
        user = UserService.get_user_by_id(db, token_data.user_id)
        if not user or not user.is_active:
            return None
        
        return token_data
    except Exception:
        return None


# Common dependencies
CurrentUser = Depends(get_current_active_user)
CurrentAdmin = Depends(get_current_admin_user)
OptionalUser = Depends(optional_current_user)
