# syntax=docker/dockerfile:1
# RPPS in a container, from the released wheels on PyPI (nothing is compiled, and nothing here is copied in)
#
#   docker build -t rpps .                              the CPU (and radios): the default
#   docker build --target gpu -t rpps:gpu .             AMD and Intel GPUs, through Mesa's Vulkan drivers
#   docker build --target nvidia -t rpps:nvidia .       NVIDIA GPUs, through the NVIDIA container toolkit
#
#   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/data" rpps rx ...     files: mount them at /data
#   docker run --rm --device /dev/bus/usb rpps monitor --device hackrf ...     a radio on USB
#   docker run --rm --device /dev/dri rpps:gpu info                            an AMD or Intel GPU
#   docker run --rm --gpus all rpps:nvidia info                                an NVIDIA GPU
ARG PYTHON_VERSION=3.13
ARG DEBIAN=trixie
# The release installed, and the pysdrlib it works with: change the two together (--build-arg).
# 0.10.1 names sample formats as pysdrlib did before 0.9 ("ci16t"), though it does not refuse a newer one
ARG RPPS_VERSION=0.10.1
ARG PYSDRLIB="<0.9"

# ---- what every image shares
FROM python:${PYTHON_VERSION}-slim-${DEBIAN} AS runtime
# (a home any --user can write: caches, and the images a USRP or bladeRF downloads)
RUN useradd --uid 1000 --create-home rpps \
    && install -d -o rpps -g rpps /data /home/rpps/.cache \
    && chmod 1777 /home/rpps /home/rpps/.cache
ENV HOME=/home/rpps PYTHONUNBUFFERED=1
ARG RPPS_VERSION PYSDRLIB
WORKDIR /data
# (`monitor` stops cleanly on SIGINT; the first process of a container ignores SIGTERM)
STOPSIGNAL SIGINT
ENTRYPOINT ["rpps"]
CMD ["info"]

# ---- AMD, Intel (--device /dev/dri)
FROM runtime AS gpu
RUN apt-get update && apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/*
# (--only-binary: no wheel is an error, not a build without the kernels)
RUN pip install --no-cache-dir --only-binary=rpps,pysdrlib "rpps[gpu]==${RPPS_VERSION}" "pysdrlib[remote]${PYSDRLIB}" \
    && python -c "import rpps._native"
USER rpps

# ---- NVIDIA (--gpus all): the container toolkit brings the driver's own Vulkan, the image only what it loads
FROM runtime AS nvidia
RUN apt-get update && apt-get install -y --no-install-recommends libvulkan1 libegl1 libgl1 libxext6 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --only-binary=rpps,pysdrlib "rpps[gpu]==${RPPS_VERSION}" "pysdrlib[remote]${PYSDRLIB}" \
    && python -c "import rpps._native"
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility
USER rpps

# ---- the CPU. Last, so that it is what `docker build .` gives
FROM runtime AS cpu
RUN pip install --no-cache-dir --only-binary=rpps,pysdrlib "rpps==${RPPS_VERSION}" "pysdrlib[remote]${PYSDRLIB}" \
    && python -c "import rpps._native"
USER rpps
