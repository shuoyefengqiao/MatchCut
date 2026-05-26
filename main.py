import sys
import os
import argparse
from core.frame_matcher_system import FrameMatchingSystem


def main():
    parser = argparse.ArgumentParser(description='智能帧匹配自动剪辑系统')

    # 修正：使用 default 参数设置默认值，help 参数只用于帮助说明
    parser.add_argument('--video1', type=str,
                        default=r'E:/MatchCut/frame_matching_system/test/v9.mp4',
                        help='第一个视频路径')
    parser.add_argument('--video2', type=str,
                        default=r'E:/MatchCut/frame_matching_system/test/v10.mp4',
                        help='第二个视频路径')
    parser.add_argument('--output', type=str,
                        default=r'E:/MatchCut/frame_matching_system/output/result(9).mp4',
                        help='输出视频路径')
    parser.add_argument('--similarity', type=float, default=0.7, help='相似度阈值')
    parser.add_argument('--max_matches', type=int, default=20, help='最大匹配数')
    parser.add_argument('--gui', action='store_true', help='启动图形界面')

    args = parser.parse_args()

    if args.gui:
        # 启动图形界面
        try:
            from ui import main as ui_main
            ui_main()
        except ImportError as e:
            print(f"图形界面导入失败: {e}")
            print("请尝试使用命令行模式")
            return
    else:
        # 命令行模式 - 现在使用默认值
        video1_path = args.video1
        video2_path = args.video2
        output_path = args.output

        print(f"使用的视频1路径: {video1_path}")
        print(f"使用的视频2路径: {video2_path}")
        print(f"输出路径: {output_path}")
        print()

        # 检查视频文件是否存在
        if not os.path.exists(video1_path):
            print(f"错误: 视频文件不存在 {video1_path}")
            print("请检查以下可能的问题:")
            print("1. 文件路径是否正确")
            print("2. 文件扩展名是否正确 (.mp4, .avi, 等)")
            print("3. 文件是否被移动或删除")
            return

        if not os.path.exists(video2_path):
            print(f"错误: 视频文件不存在 {video2_path}")
            return

        # 创建输出目录
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
            print(f"已创建输出目录: {output_dir}")

        # 初始化系统
        system = FrameMatchingSystem()

        # 更新配置
        config = {
            'similarity_threshold': args.similarity,
            'max_matches': args.max_matches
        }
        system.update_config(config)

        try:
            print("开始处理视频...")
            print(f"视频1: {video1_path}")
            print(f"视频2: {video2_path}")
            print(f"输出: {output_path}")
            print(f"相似度阈值: {args.similarity}")
            print(f"最大匹配数: {args.max_matches}")
            print("-" * 50)

            # 提取特征
            print("步骤1: 提取视频特征...")
            embeddings1 = system.extract_embeddings(video1_path)
            embeddings2 = system.extract_embeddings(video2_path)
            print(f"视频1特征数: {len(embeddings1)}")
            print(f"视频2特征数: {len(embeddings2)}")

            # 寻找匹配点
            print("步骤2: 寻找匹配剪辑点...")
            cuts = system.find_matching_cuts(video1_path, video2_path, embeddings1, embeddings2)
            print(f"找到 {len(cuts)} 个匹配点")

            if cuts:
                # 显示前5个最佳匹配
                print("最佳匹配点:")
                for i, cut in enumerate(cuts[:5]):
                    print(
                        f"  {i + 1}. 时间: {cut['video1_time']:.2f}s -> {cut['video2_time']:.2f}s, 相似度: {cut['similarity']:.3f}")

                # 生成最终视频
                print("步骤3: 生成最终视频...")
                system.create_final_video(video1_path, video2_path, cuts, output_path)
                print(f"视频生成完成: {output_path}")
            else:
                print("未找到足够的匹配点，请尝试降低相似度阈值")

        except Exception as e:
            print(f"处理过程中出错: {str(e)}")
            import traceback
            traceback.print_exc()


if __name__ == '__main__':
    main()