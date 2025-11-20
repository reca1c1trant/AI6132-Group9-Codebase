import json
import sys

def calculate_averages(json_file):
    """读取JSON文件并计算所有指标的平均值"""
    
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"错误: 文件 {json_file} 不存在")
        return
    except json.JSONDecodeError:
        print(f"错误: {json_file} 不是有效的JSON文件")
        return
    
    if not data:
        print("错误: JSON文件为空")
        return
    
    # 初始化指标总和
    metrics = {
        "PSNR": 0.0,
        "SSIM": 0.0,
        "LPIPS": 0.0,
        "LMD": 0.0,
        "FPS": 0.0
    }
    
    video_count = len(data)
    
    # 累加所有视频的指标
    for video_name, video_metrics in data.items():
        for metric in metrics.keys():
            if metric in video_metrics:
                metrics[metric] += video_metrics[metric]
    
    # 计算平均值
    averages = {metric: value / video_count for metric, value in metrics.items()}
    
    # 打印结果
    print("=" * 50)
    print(f"总共评估了 {video_count} 个视频")
    print("=" * 50)
    print(f"平均 PSNR:  {averages['PSNR']:.2f}")
    print(f"平均 SSIM:  {averages['SSIM']:.4f}")
    print(f"平均 LPIPS: {averages['LPIPS']:.4f}")
    print(f"平均 LMD:   {averages['LMD']:.4f}")
    print(f"平均 FPS:   {averages['FPS']:.2f}")
    print("=" * 50)
    
    # 保存平均值到新的JSON文件
    output_file = "video_metrics_average.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(averages, f, indent=2, ensure_ascii=False)
    
    print(f"平均值已保存到 {output_file}")

if __name__ == "__main__":
    json_file = "video_metrics.json"
    
    if len(sys.argv) > 1:
        json_file = sys.argv[1]
    
    calculate_averages(json_file)
