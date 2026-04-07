import os
import sys

# 获取moviepy路径
try:
    import moviepy
    moviepy_dir = os.path.dirname(moviepy.__file__)
    print(f'moviepy directory: {moviepy_dir}')
    
    print('\nContents of moviepy directory:')
    for item in os.listdir(moviepy_dir):
        print(f'  {item}')
        
    # 检查editor模块
    editor_path = os.path.join(moviepy_dir, 'editor.py')
    if os.path.exists(editor_path):
        print(f'\neditor.py exists at: {editor_path}')
    else:
        print(f'\neditor.py NOT found at: {editor_path}')
        
    # 检查是否有editor目录
    editor_dir = os.path.join(moviepy_dir, 'editor')
    if os.path.exists(editor_dir) and os.path.isdir(editor_dir):
        print(f'editor directory exists at: {editor_dir}')
        print('Contents of editor directory:')
        for item in os.listdir(editor_dir):
            print(f'  {item}')
    else:
        print(f'editor directory NOT found at: {editor_dir}')
        
except ImportError as e:
    print(f'Error importing moviepy: {e}')
except Exception as e:
    print(f'Error: {e}')
