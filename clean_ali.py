
import time
import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, floor, sum as _sum, broadcast

def main():
    print("🚀 正在初始化 Spark 环境 (针对 214 节点极致优化版)...")
    start_time = time.time()
    
    # 自动识别虚拟环境中的 Python 路径
    python_path = os.popen('which python').read().strip()
    os.environ['PYSPARK_PYTHON'] = python_path
    os.environ['PYSPARK_DRIVER_PYTHON'] = python_path

    # 1. 初始化 SparkSession
    # 内存设为 200G，留足余量给系统；显式绑定 127.0.0.1 解决网络报错
    spark = SparkSession.builder \
        .appName("Alibaba_Trace_Final_Cleaner") \
        .master("local[*]") \
        .config("spark.driver.memory", "200g") \
        .config("spark.executor.memory", "200g") \
        .config("spark.driver.host", "127.0.0.1") \
        .config("spark.driver.bindAddress", "127.0.0.1") \
        .config("spark.sql.shuffle.partitions", "400") \
        .config("spark.default.parallelism", "400") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    # 🎯 路径配置
    BASE_DIR = "/public/ixnew/exp/data"
    META_PATH = f"{BASE_DIR}/container_meta.csv"
    USAGE_PATH = f"{BASE_DIR}/container_usage.csv"
    OUTPUT_PATH = f"{BASE_DIR}/cleaned_app_usage.parquet"

    # --- 步骤 2: 处理 Meta 表 (由于无 Header，手动指定 8 列) ---
    print(f"📊 正在加载元数据 (维度表): {META_PATH} ...")
    meta_columns = [
        "container_id", "machine_id", "time_stamp", "app_du", 
        "status", "cpu_request", "cpu_limit", "mem_size"
    ]
    
    meta_df = spark.read.csv(META_PATH, header=False).toDF(*meta_columns)
    
    # 过滤运行中的容器，并广播小表
    valid_meta = meta_df.filter(col("status") == "started") \
                        .select("container_id", "app_du") \
                        .dropDuplicates(["container_id"])
    
    valid_meta = broadcast(valid_meta)

    # --- 步骤 3: 处理 Usage 大表 (由于无 Header，手动指定 11 列) ---
    print(f"⏳ 正在扫描 170GB Usage 大表: {USAGE_PATH} ...")
    usage_columns = [
        "container_id", "machine_id", "time_stamp", "cpu_util_percent", 
        "mem_util_percent", "cpi", "mem_gpsi", "mpki", 
        "net_in", "net_out", "disk_io_percent"
    ]
    
    # 只加载前 5 列核心指标，跳过后面的性能计数器以节省资源
    usage_df = spark.read.csv(USAGE_PATH, header=False).toDF(*usage_columns) \
        .select("container_id", "time_stamp", "cpu_util_percent", "mem_util_percent")

    # 4. 时间窗重采样：对齐到 300秒 (5分钟) 窗口
    usage_df = usage_df.withColumn("time_window", floor(col("time_stamp") / 300) * 300)

    # --- 步骤 5: 执行 Join 与聚合 ---
    print("🔗 正在执行应用级数据聚合计算...")
    joined_df = usage_df.join(valid_meta, on="container_id", how="inner")

    # 6. 分组汇总：算出每个 app_du 在每个窗口的总负载
    # 注意：原始数据中利用率可能是字符串，聚合前自动处理
    aggregated_df = joined_df.groupBy("app_du", "time_window").agg(
        _sum(col("cpu_util_percent").cast("double")).alias("total_cpu"),
        _sum(col("mem_util_percent").cast("double")).alias("total_mem")
    )

    # --- 步骤 7: 写入结果 ---
    print(f"💾 正在写入 Parquet 文件: {OUTPUT_PATH} ...")
    aggregated_df.write.parquet(OUTPUT_PATH, mode="overwrite")

    end_time = time.time()
    print(f"✅ 清洗任务成功完成！")
    print(f"⏱️ 总耗时: {(end_time - start_time)/60:.2f} 分钟。")
    
    spark.stop()

if __name__ == "__main__":
    main()root@214:/home/exp/scripts# 