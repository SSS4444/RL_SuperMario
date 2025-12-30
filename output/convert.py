import os
from moviepy import VideoFileClip
import moviepy.video.fx as vfx  # 导入特效模块


def batch_convert_mp4_to_gif(source_folder, output_folder, target_width=480, fps=10):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    files = [f for f in os.listdir(source_folder) if f.lower().endswith('.mp4')]

    print(f"检测到新版本 MoviePy，开始处理 {len(files)} 个文件...")

    for filename in files:
        input_path = os.path.join(source_folder, filename)
        output_path = os.path.join(output_folder, os.path.splitext(filename)[0] + ".gif")

        try:
            # 1. 加载视频
            clip = VideoFileClip(input_path)

            # 2. 新版缩放方式 (使用 vfx.resize)
            # 或者尝试使用 clip.resized(width=target_width)
            clip_resized = clip.with_effects([vfx.Resize(width=target_width)])

            # 3. 写入文件
            # 注意：新版可能需要指定使用哪个像素格式
            clip_resized.write_gif(output_path, fps=fps, logger=None)

            clip.close()
            print(f"✅ 成功: {filename}")

        except Exception as e:
            print(f"❌ 失败 {filename}: {e}")


if __name__ == "__main__":
    batch_convert_mp4_to_gif("./mp4", "./gif_output")