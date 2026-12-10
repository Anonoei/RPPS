# syntax=docker/dockerfile:1
# RPPS in a container, from the released wheel on PyPI: nothing is compiled (docs/guide/docker.md)
#
#   cd docker && docker compose up -d                   a monitor of a radio (compose.yaml)
#   docker build -t rpps docker                         only the image
#   docker run --rm rpps info                           any other rpps command
#
# This checkout in place of the release: Dockerfile.source
FROM python:3.13-slim-trixie
# (a home any --user can write: caches, and the images a USRP or bladeRF downloads)
RUN useradd --uid 1000 --create-home rpps \
    && install -d -o rpps -g rpps /data /home/rpps/.cache \
    && chmod 1777 /home/rpps /home/rpps/.cache
ENV HOME=/home/rpps PYTHONUNBUFFERED=1
WORKDIR /data
# What a GPU is reached through: the Vulkan loader, Mesa's drivers (AMD, Intel), and what NVIDIA's own driver loads
RUN apt-get update && apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers libegl1 libgl1 libxext6 \
    && rm -rf /var/lib/apt/lists/*
# The release installed, and the pysdrlib it works with: 0.10.1 names sample formats as pysdrlib did before 0.9, though
# it does not refuse a newer one (--only-binary: no wheel is an error, not a build without the kernels)
RUN pip install --no-cache-dir --only-binary=rpps,pysdrlib "rpps[gpu]==0.10.1" "pysdrlib[remote]<0.9" \
    && python -c "import rpps._native"
USER rpps
# (`monitor` stops cleanly on SIGINT; the first process of a container ignores SIGTERM)
STOPSIGNAL SIGINT
ENTRYPOINT ["rpps"]
CMD ["info"]
