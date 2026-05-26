import cv2
import os
import numpy as np
from typing import List, Dict, Any
import tempfile


class VideoProcessor:
    def __init__(self, config):
        self.config = config
        self.ffmpeg_available = False
        print("使用OpenCV视频处理方案")

    def merge_videos_with_cuts(self, video1_path: str, video2_path: str,
                               cuts: List[Dict[str, Any]], output_path: str):
        """根据剪辑点合并视频"""
        if not cuts:
            print("没有找到剪辑点")
            return

        print("使用OpenCV合并视频...")
        self._merge_with_opencv_fixed(video1_path, video2_path, cuts, output_path)

    def _merge_with_opencv_fixed(self, video1_path: str, video2_path: str,
                                 cuts: List[Dict[str, Any]], output_path: str):
        """修复版的OpenCV视频合并"""
        print(f"开始创建视频，输出路径: {output_path}")

        # 确保输出目录存在
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
            print(f"已创建输出目录: {output_dir}")

        # 打开输入视频
        cap1 = cv2.VideoCapture(video1_path)
        cap2 = cv2.VideoCapture(video2_path)

        if not cap1.isOpened() or not cap2.isOpened():
            print("错误: 无法打开输入视频文件")
            return

        # 获取视频信息
        fps = int(cap1.get(cv2.CAP_PROP_FPS))
        if fps == 0:
            fps = 30  # 默认值

        width = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"视频信息: {width}x{height}, {fps}fps")

        # 尝试不同的视频编码器
        codecs = [
            ('mp4v', 'MP4V'),
            ('avc1', 'H264'),
            ('xvid', 'XVID'),
            ('mjpg', 'MJPG')
        ]

        out = None
        successful_codec = None

        for codec_name, codec_desc in codecs:
            try:
                fourcc = cv2.VideoWriter_fourcc(*codec_name)
                test_output = output_path.replace('.mp4', f'_{codec_name}.mp4')
                out = cv2.VideoWriter(test_output, fourcc, fps, (width, height))

                if out.isOpened():
                    print(f"✓ 使用编码器 {codec_desc} ({codec_name}) 成功")
                    successful_codec = codec_name
                    output_path = test_output  # 使用测试输出路径
                    break
                else:
                    out.release()
                    print(f"✗ 编码器 {codec_desc} 失败")
            except Exception as e:
                print(f"编码器 {codec_desc} 错误: {e}")

        if out is None or not out.isOpened():
            print("错误: 所有视频编码器都失败，尝试创建图像序列")
            self._create_image_sequence(video1_path, video2_path, cuts, output_path)
            return

        total_frames = 0
        success_count = 0
        fail_count = 0

        try:
            # 简化方案：只使用前5个匹配点创建短视频
            for i, cut in enumerate(cuts[:5]):
                print(f"处理匹配点 {i + 1}/{min(5, len(cuts))}")

                # 从video1获取帧
                frame1_pos = int(cut['video1_time'] * fps)
                cap1.set(cv2.CAP_PROP_POS_FRAMES, frame1_pos)
                ret1, frame1 = cap1.read()

                # 从video2获取帧
                frame2_pos = int(cut['video2_time'] * fps)
                cap2.set(cv2.CAP_PROP_POS_FRAMES, frame2_pos)
                ret2, frame2 = cap2.read()

                if ret1 and ret2:
                    # 写入video1的帧 (显示0.5秒)
                    for _ in range(int(fps * 0.5)):
                        out.write(frame1)
                        total_frames += 1
                        success_count += 1

                    # 创建简单的过渡效果 (5帧)
                    for j in range(5):
                        alpha = j / 4.0
                        if frame1.shape == frame2.shape:
                            blended = cv2.addWeighted(frame1, 1 - alpha, frame2, alpha, 0)
                            out.write(blended)
                        else:
                            out.write(frame2)
                        total_frames += 1
                        success_count += 1

                    # 写入video2的帧 (显示0.5秒)
                    for _ in range(int(fps * 0.5)):
                        out.write(frame2)
                        total_frames += 1
                        success_count += 1
                else:
                    fail_count += 1

            print(f"视频写入完成: 成功 {success_count} 帧, 失败 {fail_count} 帧")

        except Exception as e:
            print(f"视频生成错误: {e}")
        finally:
            cap1.release()
            cap2.release()
            out.release()
            print(f"视频写入器已释放")

            # 检查输出文件
            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path)
                print(f"✓ 视频文件已创建: {output_path}")
                print(f"文件大小: {file_size} 字节")
                print(f"总帧数: {total_frames}")
                print(f"使用的编码器: {successful_codec}")
            else:
                print(f"✗ 视频文件未创建: {output_path}")
                print("尝试备用方案...")
                self._create_simple_montage(video1_path, video2_path, cuts)

    def _create_image_sequence(self, video1_path: str, video2_path: str,
                               cuts: List[Dict[str, Any]], output_dir: str):
        """创建图像序列作为备用方案"""
        print("创建图像序列...")

        # 创建输出目录
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        cap1 = cv2.VideoCapture(video1_path)
        cap2 = cv2.VideoCapture(video2_path)

        fps = int(cap1.get(cv2.CAP_PROP_FPS))
        if fps == 0:
            fps = 30

        frame_count = 0

        try:
            for i, cut in enumerate(cuts[:10]):  # 只处理前10个匹配点
                # 从video1保存帧
                frame1_pos = int(cut['video1_time'] * fps)
                cap1.set(cv2.CAP_PROP_POS_FRAMES, frame1_pos)
                ret1, frame1 = cap1.read()

                if ret1:
                    frame1_path = os.path.join(output_dir, f"frame_{frame_count:06d}_v1.jpg")
                    cv2.imwrite(frame1_path, frame1)
                    frame_count += 1

                # 从video2保存帧
                frame2_pos = int(cut['video2_time'] * fps)
                cap2.set(cv2.CAP_PROP_POS_FRAMES, frame2_pos)
                ret2, frame2 = cap2.read()

                if ret2:
                    frame2_path = os.path.join(output_dir, f"frame_{frame_count:06d}_v2.jpg")
                    cv2.imwrite(frame2_path, frame2)
                    frame_count += 1

            print(f"✓ 图像序列已保存到: {output_dir}")
            print(f"共保存 {frame_count} 张图片")

        except Exception as e:
            print(f"图像序列创建错误: {e}")
        finally:
            cap1.release()
            cap2.release()

    def _create_simple_montage(self, video1_path: str, video2_path: str, cuts: List[Dict[str, Any]]):
        """创建最简单的蒙太奇"""
        print("创建简单蒙太奇...")

        # 在当前目录创建输出
        output_path = "simple_output.mp4"

        # 创建测试视频
        width, height = 640, 480
        fps = 30

        # 使用最兼容的编码器
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        if not out.isOpened():
            print("无法创建输出视频，使用AVI格式")
            output_path = "simple_output.avi"
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        if out.isOpened():
            # 创建简单的测试视频
            for i in range(100):  # 3秒视频
                # 创建彩色帧
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                color = (i * 2) % 255
                frame[:, :] = [color, 255 - color, (color + 128) % 255]

                # 添加文本
                font = cv2.FONT_HERSHEY_SIMPLEX
                text = f"Match Points: {len(cuts)}"
                cv2.putText(frame, text, (50, height // 2), font, 1, (255, 255, 255), 2)

                out.write(frame)

            out.release()

            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path)
                print(f"✓ 简单视频已创建: {output_path}")
                print(f"文件大小: {file_size} 字节")
            else:
                print("✗ 简单视频创建失败")
        else:
            print("✗ 无法初始化视频写入器")