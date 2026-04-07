from moviepy.video.io.VideoFileClip import VideoFileClip
import os
import sys

def convert_video(input_path, output_path):
    print('Loading video...')
    try:
        clip = VideoFileClip(input_path)
        print(f'Original video info: duration={clip.duration}s, size={clip.size}, fps={clip.fps}')
        
        # 转换为H.264编码的MP4
        print('Converting video...')
        clip.write_videofile(
            output_path,
            codec='libx264',
            audio_codec='aac',
            temp_audiofile='temp-audio.m4a',
            remove_temp=True,
            fps=clip.fps,
            preset='fast'
        )
        print(f'Video converted successfully to: {output_path}')
        
        # 检查文件是否存在
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
            print(f'Converted file size: {file_size:.2f} MB')
            return True
        else:
            print('Error: Converted file not found')
            return False
            
    except Exception as e:
        print(f'Error converting video: {e}')
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    input_path = 'web-accident/frontend/public/pictures/1111.mp4'
    output_path = 'web-accident/frontend/public/pictures/1111_converted.mp4'
    
    # 检查输入文件是否存在
    if not os.path.exists(input_path):
        print(f'Error: Input file not found at {input_path}')
        sys.exit(1)
    
    success = convert_video(input_path, output_path)
    if success:
        print('Conversion completed successfully!')
    else:
        print('Conversion failed!')
        sys.exit(1)
