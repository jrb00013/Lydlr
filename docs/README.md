# Lydlr Documentation

This directory contains all documentation for the Lydlr Revolutionary Compression System, organized by category.

## Documentation Structure

### Architecture
- **[ARCHITECTURE.md](architecture/ARCHITECTURE.md)** - System architecture overview
- **[DESIGN_WALKTHROUGH.md](architecture/DESIGN_WALKTHROUGH.md)** - Detailed design walkthrough
- **[NEURAL_COMPRESSION_RD_PLAN.md](architecture/NEURAL_COMPRESSION_RD_PLAN.md)** - Rate–distortion design + implementation plan
- **[TRUE_RATE_APPLIED_MATH.md](architecture/TRUE_RATE_APPLIED_MATH.md)** - Proxy entropy vs countable wire bits
- **[TRAINING_DATA_APPLIED_MATH.md](architecture/TRAINING_DATA_APPLIED_MATH.md)** - Why noise failed; structured synthetic data invariants
- **[RD_STABILITY_APPLIED_MATH.md](architecture/RD_STABILITY_APPLIED_MATH.md)** - Why D spiked; bounded KL / dimensionless rate
- **[VISION_CODEC_V4_APPLIED_MATH.md](architecture/VISION_CODEC_V4_APPLIED_MATH.md)** - Why v3 RD inverted; spatial intra, skip blocks, alphabet bound
- **[HYBRID_MULTIMODAL_CODEC.md](architecture/HYBRID_MULTIMODAL_CODEC.md)** - Camera + LiDAR + IMU + audio countable edge codec
- **[DATA_LAYER.md](architecture/DATA_LAYER.md)** - Data layer
- **[REALTIME_EDGE_PATH.md](architecture/REALTIME_EDGE_PATH.md)** - Realtime edge path
- **[ROS2_COMMUNICATION.md](architecture/ROS2_COMMUNICATION.md)** - ROS2 communication

### Deployment
- **[DOCKER_DEPLOYMENT_GUIDE.md](deployment/DOCKER_DEPLOYMENT_GUIDE.md)** - Docker deployment instructions

### Guides
- **[QUICK_START.md](guides/QUICK_START.md)** - Quick start guide
- **[TRAINING_GUIDE.md](guides/TRAINING_GUIDE.md)** - Model training guide
- **[FULL_RD_TRAIN_HANDOFF.md](guides/FULL_RD_TRAIN_HANDOFF.md)** - Full RD train requirements, ETA, resume / leave-off
- **[JETSON_ORIN_DEMO.md](guides/JETSON_ORIN_DEMO.md)** - Orin deploy: edge install, ONNX/TRT, true-rate claims
- **[WEB_INTERFACE_GUIDE.md](guides/WEB_INTERFACE_GUIDE.md)** - Web interface usage guide
- **[INTEGRATION_GUIDE.md](guides/INTEGRATION_GUIDE.md)** - Integration guide
- **[README_LAUNCH.md](guides/README_LAUNCH.md)** - Launch instructions

### Summaries
- **[COMPLETE_SYSTEM_README.md](summaries/COMPLETE_SYSTEM_README.md)** - Complete system overview
- **[REVOLUTIONARY_SYSTEM_SUMMARY.md](summaries/REVOLUTIONARY_SYSTEM_SUMMARY.md)** - Revolutionary system summary
- **[ENHANCEMENTS_SUMMARY.md](summaries/ENHANCEMENTS_SUMMARY.md)** - Enhancements summary

## Quick Links

- Main README: [../README.md](../README.md)
- Docker Compose: [../docker-compose.yml](../docker-compose.yml)

