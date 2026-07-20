# Alibaba Cluster Trace 2018 Package

This directory collects the Alibaba Cluster Trace 2018 preprocessing script, the cleaned application-level data used in the paper, and the offline result materials derived from those data.

## Directory Overview

- `clean_ali.py`: container metadata and usage aggregation script
- `data_pre.py`: downstream data preparation script
- `data/`: copied application-level datasets used in the experiments
- `offline_prediction/`: offline benchmark results for the 25-app experiment
- `offline_prediction_7230/`: `app_7230` visualization figures used in the paper

## Original Preprocessing Notes

### 1. Container Metadata Cleaning

The container metadata is loaded and only records with
`status == "started"` are retained. The fields `container_id` and
`app_du` are extracted, and duplicate `container_id` values are removed
to build a mapping between containers and applications.

## 2. Resource Usage Field Selection

Only the following fields are retained from the container resource usage
records:

- `container_id`
- `time_stamp`
- `cpu_util_percent`
- `mem_util_percent`

Other performance-counter fields that are not required for this study are
excluded from subsequent processing.

## 3. Time Window Alignment

The original monitoring records are aligned to fixed five-minute windows
using:

```text
time_window = floor(time_stamp / 300) * 300
```

This converts the original container-level monitoring records into a
regularly sampled time series.

## 4. Data Joining

The resource usage records are inner-joined with the container metadata
using `container_id`. This associates each resource usage record with its
corresponding application identified by `app_du`.

## 5. Application-Level Aggregation

The joined records are grouped by `app_du` and `time_window`. CPU and
memory utilization values from all containers belonging to the same
application are summed to obtain:

- `total_cpu`
- `total_mem`

This produces application-level workload sequences instead of
single-container resource sequences.

## 6. Time-Series Regularization

For each application, the sequence is sorted by `time_window`, duplicate
timestamps are removed, and a continuous five-minute time index is
constructed.

Each application sequence is standardized to 2304 time points,
corresponding to eight days of observations. Missing CPU and memory values
are filled using forward filling followed by backward filling, ensuring
that the resulting sequence contains no missing values.

## 7. Chronological Data Splitting

The data is divided according to chronological order without random
shuffling:

- The first 1441 time points are used as the training portion.
- The remaining 863 time points are used as the testing portion.

This preserves the temporal order of the observations and prevents future
records from being included in the earlier portion of the dataset.

## 8. Data Normalization

A Min-Max scaler is fitted using only the training portion. The same
scaling parameters are then applied to both the training and testing
portions.

The testing portion is excluded when calculating the minimum and maximum
values, preventing information leakage from future observations.
