from datetime import datetime, timedelta
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from app.database.database import get_db
from app.api.users import UserService
from app.utils.auth import create_user_token, get_token_expiration
from app.schemas.user import (
    Token, LoginRequest, RegisterRequest, UserResponse, 
    PasswordChangeRequest, UserCreate, UserUpdate
)
from app.api.deps import CurrentUser, TokenData

router = APIRouter(prefix="/auth", tags=["authentication"])


@router.post("/login", response_model=Token)
async def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db)
):
    """
    Login with username/email and password.
    """
    user = UserService.authenticate_user(db, form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    access_token = create_user_token(user.id, user.username, user.role)
    expires_at = get_token_expiration()
    now = datetime.utcnow()
    expires_in = int((expires_at - now).total_seconds())
    
    return Token(
        access_token=access_token,
        token_type="bearer",
        expires_in=expires_in
    )


@router.post("/login/json", response_model=Token)
async def login_json(
    login_data: LoginRequest,
    db: Session = Depends(get_db)
):
    """
    Login with JSON data.
    """
    user = UserService.authenticate_user(db, login_data.username, login_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    access_token = create_user_token(user.id, user.username, user.role)
    expires_at = get_token_expiration()
    now = datetime.utcnow()
    expires_in = int((expires_at - now).total_seconds())
    
    return Token(
        access_token=access_token,
        token_type="bearer",
        expires_in=expires_in
    )


@router.post("/register", response_model=UserResponse)
async def register(
    register_data: RegisterRequest,
    db: Session = Depends(get_db)
):
    """
    Register a new user.
    """
    user = UserService.create_user(db, UserCreate(
        username=register_data.username,
        email=register_data.email,
        password=register_data.password
    ))
    
    return UserResponse.from_orm(user)


@router.post("/refresh", response_model=Token)
async def refresh_token(
    current_user: TokenData = CurrentUser
):
    """
    Refresh the access token.
    """
    access_token = create_user_token(current_user.user_id, current_user.username, current_user.role)
    expires_at = get_token_expiration()
    now = datetime.utcnow()
    expires_in = int((expires_at - now).total_seconds())
    
    return Token(
        access_token=access_token,
        token_type="bearer",
        expires_in=expires_in
    )


@router.post("/change-password")
async def change_password(
    password_data: PasswordChangeRequest,
    current_user: TokenData = CurrentUser,
    db: Session = Depends(get_db)
):
    """
    Change the current user's password.
    """
    success = UserService.change_password(
        db, current_user.user_id, password_data.current_password, password_data.new_password
    )
    
    if not success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to change password"
        )
    
    return {"message": "Password changed successfully"}


@router.get("/me", response_model=UserResponse)
async def get_current_user_info(
    current_user: TokenData = CurrentUser,
    db: Session = Depends(get_db)
):
    """
    Get current user information.
    """
    user = UserService.get_user_by_id(db, current_user.user_id)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )
    
    return UserResponse.from_orm(user)


@router.post("/logout")
async def logout():
    """
    Logout the current user.
    Note: Since JWT is stateless, the client should discard the token.
    """
    return {"message": "Successfully logged out"}


@router.put("/me", response_model=UserResponse)
async def update_current_user(
    user_data: UserUpdate,
    current_user: TokenData = CurrentUser,
    db: Session = Depends(get_db)
):
    """
    Update current user information.
    """
    user = UserService.update_user(db, current_user.user_id, user_data)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )
    
    return UserResponse.from_orm(user)


@router.delete("/account")
async def delete_account(
    password_data: PasswordChangeRequest,
    current_user: TokenData = CurrentUser,
    db: Session = Depends(get_db)
):
    """
    Delete current user account.
    """
    # First verify the password
    user = UserService.authenticate_user(db, current_user.username, password_data.current_password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect password"
        )
    
    # Delete the account
    success = UserService.delete_user(db, current_user.user_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete account"
        )
    
    return {"message": "Account deleted successfully"}


import os
import uuid
from fastapi import File, UploadFile
from PIL import Image
import io

@router.post("/avatar")
async def upload_avatar(
    file: UploadFile = File(...),
    current_user: TokenData = CurrentUser,
    db: Session = Depends(get_db)
):
    """
    Upload user avatar.
    """
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only image files are allowed"
        )
    
    # Read file content
    contents = await file.read()
    
    try:
        # Validate it's actually an image
        image = Image.open(io.BytesIO(contents))
        image.verify()  # Verify it's a valid image
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image file"
        )
    
    # Generate unique filename
    file_extension = os.path.splitext(file.filename)[1] or '.jpg'
    filename = f"{uuid.uuid4().hex}{file_extension}"
    
    # Ensure uploads directory exists
    upload_dir = "uploads/avatars"
    os.makedirs(upload_dir, exist_ok=True)
    
    # Save file
    file_path = os.path.join(upload_dir, filename)
    with open(file_path, "wb") as f:
        f.write(contents)
    
    # Create URL for the avatar
    avatar_url = f"/static/avatars/{filename}"
    
    # Also save to static directory for serving
    static_dir = "static/avatars"
    os.makedirs(static_dir, exist_ok=True)
    static_path = os.path.join(static_dir, filename)
    with open(static_path, "wb") as f:
        f.write(contents)
    
    # Update user's avatar_url in database
    user = UserService.get_user_by_id(db, current_user.user_id)
    if user:
        user.avatar_url = avatar_url
        db.commit()
        db.refresh(user)
    
    # Return full URL for frontend
    base_url = "http://localhost:8000"
    full_url = f"{base_url}{avatar_url}"
    
    return {
        "message": "Avatar uploaded successfully",
        "url": full_url,
        "filename": filename
    }


@router.get("/export-data")
async def export_user_data(
    current_user: TokenData = CurrentUser,
    db: Session = Depends(get_db)
):
    """
    Export user data.
    """
    # This would generate and return user data export
    user_stats = UserService.get_user_stats(db, current_user.user_id)
    return {
        "message": "Data export requested",
        "user_data": user_stats,
        "export_url": None  # URL to download the export file
    }


@router.get("/check-username/{username}")
async def check_username_availability(
    username: str,
    db: Session = Depends(get_db)
):
    """
    Check if a username is available.
    """
    user = UserService.get_user_by_username(db, username)
    return {"available": user is None}


@router.get("/check-email/{email}")
async def check_email_availability(
    email: str,
    db: Session = Depends(get_db)
):
    """
    Check if an email is available.
    """
    user = UserService.get_user_by_email(db, email)
    return {"available": user is None}
