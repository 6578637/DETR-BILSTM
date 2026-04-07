from moviepy.video.io.VideoFileClip import VideoFileClip
import os
import sys

def convert_video(input_path, output_path):
    """转换视频为Web兼容的H.264/AAC格式"""
    print(f'转换: {os.path.basename(input_path)} -> {os.path.basename(output_path)}')
    
    try:
        # 加载视频
        clip = VideoFileClip(input_path)
        print(f'  原始信息: {clip.duration:.2f}s, {clip.size}, {clip.fps:.2f}fps')
        
        # 转换为H.264编码的MP4
        clip.write_videofile(
            output_path,
            codec='libx264',      # H.264编码
            audio_codec='aac',    # AAC音频
            temp_audiofile='temp-audio.m4a',
            remove_temp=True,
            fps=clip.fps,
            preset='fast',        # 平衡速度和质量
            bitrate='1000k'       # 控制文件大小
        )
        
        # 检查转换结果
        if os.path.exists(output_path):
            original_size = os.path.getsize(input_path) / (1024 * 1024)
            converted_size = os.path.getsize(output_path) / (1024 * 1024)
            print(f'  大小: {original_size:.2f}MB -> {converted_size:.2f}MB')
            print(f'  ✅ 转换成功')
            return True
        else:
            print(f'  ❌ 转换失败: 输出文件未创建')
            return False
            
    except Exception as e:
        print(f'  ❌ 转换错误: {e}')
        import traceback
        traceback.print_exc()
        return False

def main():
    # 视频文件列表
    videos = [
        ('1111.mp4', '1111_converted2.mp4'),
        ('2222.mp4', '2222_converted.mp4'),
        ('22222.mp4', '22222_converted.mp4')
    ]
    
    pictures_dir = 'web-accident/frontend/public/pictures'
    
    print("开始转换视频为Web兼容格式...")
    print("=" * 60)
    
    success_count = 0
    total_count = len(videos)
    
    for input_name, output_name in videos:
        input_path = os.path.join(pictures_dir, input_name)
        output_path = os.path.join(pictures_dir, output_name)
        
        # 检查输入文件是否存在
        if not os.path.exists(input_path):
            print(f'❌ 跳过 {input_name}: 文件不存在')
            continue
        
        # 如果输出文件已存在，跳过
        if os.path.exists(output_path):
            print(f'⚠️  跳过 {input_name}: 输出文件已存在')
            continue
        
        # 转换视频
        if convert_video(input_path, output_path):
            success_count += 1
        
        print()  # 空行分隔
    
    print("=" * 60)
    print(f"转换完成: {success_count}/{total_count} 个视频转换成功")
    
    if success_count > 0:
        print("\n更新Home.vue中的视频路径:")
        print("将原来的视频路径替换为:")
        for input_name, output_name in videos:
            print(f"  '/pictures/{input_name}' -> '/pictures/{output_name}'")
        
        print("\n或者，如果你想保留所有视频，可以更新视频数组为:")
        print("const videos = ref([")
        print("  { name: '交通事故检测示例1', src: '/pictures/1111_converted.mp4' },")
        print("  { name: '交通事故检测示例2', src: '/pictures/2222_converted.mp4' },")
        print("  { name: '交通事故检测示例3', src: '/pictures/1111_converted2.mp4' },")
        print("  { name: '交通事故检测示例4', src: '/pictures/22222_converted.mp4' }")
        print("])")

if __name__ == "__main__":
    main()
