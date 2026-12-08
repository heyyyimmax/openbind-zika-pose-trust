# OpenStructure image for dev-set scoring with the organisers' tutorial/evaluation code (it imports loguru).
# Build:  docker build --platform linux/amd64 -t ost-score:2.12.0 docker/ost-score
FROM --platform=linux/amd64 registry.scicore.unibas.ch/schwede/openstructure:2.12.0
RUN pip install --no-cache-dir --break-system-packages loguru==0.7.3
