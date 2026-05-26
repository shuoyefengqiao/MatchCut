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
        """改进版：每个匹配点取连续片段 + 平滑交叉溶解 + 去重"""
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
        fps1 = cap1.get(cv2.CAP_PROP_FPS)
        fps2 = cap2.get(cv2.CAP_PROP_FPS)
        total_frames1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
        total_frames2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))

        # 统一使用第一个视频的帧率和尺寸
        fps = int(fps1) if fps1 > 0 else 30
        width = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"视频信息: {width}x{height}, {fps}fps")

        # ------------------ 可调参数 ------------------
        context_frames = 120       # 每个匹配点前后各取多少帧
        transition_frames = 15    # 过渡帧数
        max_cuts = None           # 最多处理多少个匹配点（None 表示全部）
        # ---------------------------------------------

        # 尝试视频编码器
        codecs = [('mp4v', 'MP4V'), ('avc1', 'H264'), ('xvid', 'XVID'), ('mjpg', 'MJPG')]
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
                    output_path = test_output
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

        # 确定要处理的匹配点列表
        cuts_to_process = cuts if max_cuts is None else cuts[:max_cuts]

        # 记录上一个片段已写到的最后一帧（用于去重）
        last_end1 = -1
        last_end2 = -1

        try:
            for i, cut in enumerate(cuts_to_process):
                print(f"处理匹配点 {i+1}/{len(cuts_to_process)}")

                # ----- 视频1片段（跳过重叠部分，但保留未重叠的新帧）-----
                center_frame1 = int(cut['video1_time'] * fps1 + 0.5)
                start1 = max(0, center_frame1 - context_frames)
                end1 = min(total_frames1 - 1, center_frame1 + context_frames)

                # 若与上一个片段重叠，只从 last_end1+1 开始
                if start1 <= last_end1:
                    start1 = last_end1 + 1
                # 只有当 start1 <= end1 时才读取
                if start1 <= end1:
                    cap1.set(cv2.CAP_PROP_POS_FRAMES, start1)
                    frames1 = []
                    for _ in range(start1, end1 + 1):
                        ret, frame = cap1.read()
                        if ret:
                            frames1.append(frame)
                        else:
                            break
                    # 写入新帧
                    for frame in frames1:
                        out.write(frame)
                        total_frames += 1
                        success_count += 1
                    last_end1 = end1   # 更新已写到的最后位置
                else:
                    # 完全无新帧，但后续仍需处理过渡（使用之前的 last_frame1）
                    frames1 = []
                    # 不更新 last_end1

                # ----- 视频2片段（同样跳过重叠部分）-----
                center_frame2 = int(cut['video2_time'] * fps2 + 0.5)
                start2 = max(0, center_frame2 - context_frames)
                end2 = min(total_frames2 - 1, center_frame2 + context_frames)

                if start2 <= last_end2:
                    start2 = last_end2 + 1
                if start2 <= end2:
                    cap2.set(cv2.CAP_PROP_POS_FRAMES, start2)
                    frames2 = []
                    for _ in range(start2, end2 + 1):
                        ret, frame = cap2.read()
                        if ret:
                            frames2.append(frame)
                        else:
                            break
                    # 注意：这里不立即写入，因为要先处理过渡
                else:
                    frames2 = []

                # ----- 交叉溶解过渡（基于实际写入的最后一帧）-----
                # 获取 video1 片段的最后一帧（如果有新帧）
                if frames1:
                    last_frame1 = frames1[-1]
                else:
                    # 如果没有新帧，尝试用之前的 last_frame1（需要额外保存）
                    # 这里简化：若没有新帧，过渡可能无法生成，直接跳过过渡
                    last_frame1 = None

                # 获取 video2 片段的第一帧
                if frames2:
                    first_frame2 = frames2[0]
                else:
                    first_frame2 = None

                if last_frame1 is not None and first_frame2 is not None:
                    # 尺寸对齐
                    if last_frame1.shape != first_frame2.shape:
                        first_frame2 = cv2.resize(first_frame2, (last_frame1.shape[1], last_frame1.shape[0]))
                    for t in range(transition_frames):
                        alpha = t / (transition_frames - 1) if transition_frames > 1 else 1.0
                        blended = cv2.addWeighted(last_frame1, 1 - alpha, first_frame2, alpha, 0)
                        out.write(blended)
                        total_frames += 1
                        success_count += 1
                else:
                    # 若无法生成过渡，直接写入 video2 的第一帧（如果有）
                    if first_frame2 is not None:
                        out.write(first_frame2)
                        total_frames += 1
                        success_count += 1

                # ----- 写入 video2 片段的剩余帧（从第二帧开始）-----
                if len(frames2) > 1:
                    for frame in frames2[1:]:
                        out.write(frame)
                        total_frames += 1
                        success_count += 1
                    last_end2 = end2   # 更新已写到的最后位置
                else:
                    # 如果只有一帧且已经通过过渡写入，则不需要再写
                    pass

            print(f"视频写入完成: 成功 {success_count} 帧, 失败 {fail_count} 帧")
        except Exception as e:
            print(f"视频生成错误: {e}")
        finally:
            cap1.release()
            cap2.release()
            out.release()
            print("视频写入器已释放")

            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path)
                print(f"✓ 视频文件已创建: {output_path}")
                print(f"文件大小: {file_size} 字节")
                print(f"总帧数: {total_frames}")
                print(f"使用的编码器: {successful_codec}")
            else:
                print(f"✗ 视频文件未创建: {output_path}")
                self._create_simple_montage(video1_path, video2_path, cuts)




 
    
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