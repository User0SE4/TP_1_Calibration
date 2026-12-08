
# Camera Calibration Using OpenCV

## Overview

This project was conducted as part of the Video Sequence Analysis course of the MSc Vision and Machine Intelligence (VMI) at Université Paris Cité (2026–2027).

The objective is to estimate the intrinsic and extrinsic parameters of a smartphone camera using a checkerboard-based calibration approach.

## Objectives

- Understand the pinhole camera model.
- Establish correspondences between 3D world points and 2D image points.
- Estimate camera intrinsic and extrinsic parameters.
- Estimate lens distortion coefficients.
- Evaluate calibration accuracy using the reprojection error.

## Methodology

1. Acquisition of checkerboard images from different viewpoints.
2. Detection of checkerboard corners.
3. Selection of valid calibration images.
4. Estimation of camera parameters using OpenCV.
5. Evaluation of the calibration through reprojection error analysis.

## Experimental Setup and Results

| Parameter | Value |
|---|---|
| Camera | Samsung Galaxy A35 5G |
| Checkerboard square size | 29 mm |
| Acquired images | 20 |
| Selected images | 13 |
| RMS reprojection error | 2.643 pixels |

The calibration provides estimates of:

- Camera intrinsic matrix (K).
- Focal lengths and principal point.
- Lens distortion coefficients.
- Rotation and translation parameters.

## Repository Structure

    TP_1_Calibration/
    ├── data/              # Calibration images
    ├── notebooks/         # Experiments and analysis
    ├── results/           # Calibration outputs
    ├── src/               # Source code
    ├── requirements.txt   # Python dependencies
    └── Readme.md

## Installation

Clone the repository:

    git clone https://github.com/User0SE4/TP_1_Calibration.git
    cd TP_1_Calibration

Install the dependencies:

    pip install -r requirements.txt

## Technologies

- Python
- OpenCV
- NumPy
- Matplotlib
- Pillow
- Jupyter Notebook

## Limitations and Perspectives

Calibration accuracy can be affected by image quality, checkerboard corner detection, viewpoint diversity and the number of valid calibration images.

Potential improvements include acquiring additional images from diverse viewpoints and investigating the influence of individual images on the overall reprojection error.


