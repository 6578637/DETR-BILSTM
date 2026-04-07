import os
import subprocess
import json

videos = [
    'web-accident/frontend/public/pictures/1111_converted.mp4',
    'web-accident/frontend/public/pictures/1111.mp4',
    'web-accident/frontend/public/pictures/2222.mp4',
    'web-accident/frontend/public/pictures/22222.mp4'
]

print("检查视频编码信息...")
print("=" * 60)

for video in videos:
    print(f'\n检查视频: {os.path.basename(video)}')
    
    # 检查文件是否存在
    if not os.path.exists(video):
        print(f'  错误: 文件不存在')
        continue
    
    # 获取文件大小
    file_size = os.path.getsize(video) / (1024 * 1024)  # MB
    print(f'  文件大小: {file_size:.2f} MB')
    
    try:
        # 使用ffprobe检查视频信息
        cmd = ['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_format', '-show_streams', video]
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            info = json.loads(result.stdout)
            format_info = info.get('format', {})
            streams = info.get('streams', [])
            
            print(f'  容器格式: {format_info.get("format_name", "未知")}')
            print(f'  时长: {format_info.get("duration", "未知")}秒')
            
            video_streams = [s for s in streams if s.get('codec_type') == 'video']
            audio_streams = [s for s in streams if s.get('codec_type') == 'audio']
            
            if video_streams:
                for i, stream in enumerate(video_streams):
                    print(f'  视频流 {i+1}:')
                    print(f'    编码: {stream.get("codec_name", "未知")}')
                    print(f'    分辨率: {stream.get("width", "未知")}x{stream.get("height", "未知")}')
                    print(f'    帧率: {stream.get("r_frame_rate", "未知")}')
                    print(f'    比特率: {stream.get("bit_rate", "未知")}')
            else:
                print(f'  警告: 没有视频流')
                
            if audio_streams:
                for i, stream in enumerate(audio_streams):
                    print(f'  音频流 {i+1}:')
                    print(f'    编码: {stream.get("codec_name", "未知")}')
                    print(f'    采样率: {stream.get("sample_rate", "未知")} Hz')
            else:
                print(f'  警告: 没有音频流')
                
            # 检查是否支持Web播放
            video_codec = video_streams[0].get('codec_name', '') if video_streams else ''
            audio_codec = audio_streams[0].get('codec_name', '') if audio_streams else ''
            
            web_supported = True
            issues = []
            
            # H.264是Web标准视频编码
            if video_codec not in ['h264', 'avc1', 'libx264']:
                web_supported = False
                issues.append(f'视频编码 {video_codec} 不是Web标准(H.264)')
            
            # AAC是Web标准音频编码
            if audio_codec and audio_codec not in ['aac', 'mp3']:
                web_supported = False
                issues.append(f'音频编码 {audio_codec} 不是Web标准(AAC/MP3)')
            
            if web_supported:
                print(f'  ✅ Web兼容性: 支持在浏览器中播放')
            else:
                print(f'  ❌ Web兼容性: 可能无法在浏览器中播放')
                for issue in issues:
                    print(f'    - {issue}')
                
        else:
            print(f'  错误: 无法读取视频信息 (ffprobe错误)')
    except FileNotFoundError:
        print(f'  错误: ffprobe未安装，无法检查编码信息')
        print(f'  提示: 请安装ffmpeg (包含ffprobe)')
    except Exception as e:
        print(f'  异常: {e}')

print("\n" + "=" * 60)
print("分析总结:")
print("1. MP4文件有多种编码格式，不是所有MP4都能在浏览器中播放")
print("2. Web标准视频编码: H.264 (h264/avc1/libx264)")
print("3. Web标准音频编码: AAC 或 MP3")
print("4. 转换视频是为了确保使用Web兼容的编码格式")
print("5. 如果视频使用非标准编码(如HEVC/h265)，可能无法在浏览器中播放")
