# Docker

The files in the repository's `docker/` folder run RPPS in a container on a Linux host. By default the image installs
the released wheel from PyPI (x86_64 and aarch64), kernels included; it can also be
[built from a checkout](#building-from-source). RPPS runs as an ordinary user (`rpps`, uid 1000), in `/data`.

Docker on macOS and Windows runs containers in a virtual machine, which USB radios and GPUs don't reach by themselves.

## Files

No radio is needed. From the `docker/` folder of a copy of the repository:

```
docker build -t rpps .
docker run --rm rpps info                                        # what the container has
docker run --rm --user "$(id -u):$(id -g)" -v ./:/data rpps identify capture.sigmf-meta
```

The entry point is `rpps`, so what follows the image's name is any `rpps` command. Mount the files at `/data`, and run
as yourself (`--user`) so that what is written belongs to you. Your own definitions: mount their folder and name it
with `-e RPPS_CONFIG=/data/my_config`.

## A monitor of a radio

`compose.yaml` runs [`rpps monitor`](unknown-signals.md) on a radio: every signal it finds is identified and received,
into `docker/data/monitor/`.

Once on the host, so that the container's user may open the radio:

```
docker compose build
docker compose run --rm -T --entrypoint pysdrlib rpps udev --group plugdev | sudo tee /etc/udev/rules.d/60-pysdrlib.rules
sudo udevadm control --reload-rules      # then replug
getent group plugdev                     # its number: 46 on Debian and Ubuntu, what compose.yaml has
mkdir data                               # uid 1000's: if yours is another, sudo chown 1000 data
```

A host with no `plugdev` group: `sudo groupadd plugdev` first. If the number isn't 46, put it under `group_add` in
`compose.yaml`. Set your radio, band and gain in the `command` there. Then:

```
docker compose up -d                          # start it
docker compose logs -f                        # what it is doing
docker compose down                           # stop
```

A radio has one user at a time: stop whatever on the host holds it first.

The container is given the host's USB bus (`/dev/bus/usb` and the rule for major number 189). `--device` is not
enough for a radio that comes back with a new number, as some do once their firmware is loaded.

### FPGA images

USRPs, and bladeRFs with no FPGA image in flash, load one from the host. They go into the `cache` volume:

```
docker compose run --rm --entrypoint pysdrlib rpps images          # what the attached radios need
```

### A radio on a pysdrlib server

No USB is needed: name the server in the command, and drop `/dev/bus/usb`, `device_cgroup_rules` and `group_add`.

```yaml
    command: ["monitor", "--device", "192.168.1.10/hackrf", "--cf", "433.92M", "--fs", "2.4M", "--out", "monitor"]
```

The container's pysdrlib has to be able to talk to the server's: run the same minor version on both. A server on the
host itself is reached with `network_mode: host`, as `127.0.0.1`.

## A GPU

The image has what `--gpu` needs ([speed](speed.md)); a compose file added to `compose.yaml` hands it the GPU:

```
docker compose -f compose.yaml -f compose.gpu.yaml up -d          # AMD, Intel
docker compose -f compose.yaml -f compose.nvidia.yaml up -d       # NVIDIA, with the NVIDIA container toolkit
docker compose -f compose.yaml -f compose.gpu.yaml run --rm rpps info     # is it seen?
```

For AMD and Intel, put the number of the host's `render` group in `compose.gpu.yaml` (`getent group render`). Add
`"--gpu"` to the monitor's command to receive on it. Without compose: `--device /dev/dri --group-add <number>`, or
`--gpus all -e NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility`.

## Building from source

`Dockerfile.source` installs the checkout in place of the release, with its kernels compiled, and `compose.source.yaml`
makes the monitor use it and adds [`rpps serve`](ui.md), a page on what it finds, at <http://127.0.0.1:8350/>:

```
docker compose -f compose.yaml -f compose.source.yaml up -d --build      # the monitor and its page
docker build -f Dockerfile.source -t rpps:source ..                      # only the image
```

Give both `-f` files to later `docker compose` commands too, or they act on the release's image. The build context
holds only what the package is built from (`Dockerfile.source.dockerignore`).

`rpps serve` is in the release image too (it installs the `ui` extra).

**The page and the network.** `compose.source.yaml` publishes it to this machine only, as it asks nobody for a
password. Dropping `127.0.0.1:` opens it to whoever can reach the host (Docker publishes ports ahead of the host's
firewall rules). It answers to an IP address, `localhost` or the container's host name: to open it by the machine's
name, give the `serve` service that name as `hostname:`.

The page can record radios and run monitors of its own, in its own container (into `data/rpps_work`): of recordings,
and of radios on a network. Announcements don't cross Docker's network, so name a server under **Also ask** (or give
the `serve` service `network_mode: host`); to listen for a `tcpiq` or `udpiq` sender, publish its port. For a USB radio, give the `serve` service the USB settings the `rpps` service has,
and stop that service first: one program holds a radio.

## The image

Each release's image is published to `ghcr.io/anonoei/rpps` and `anonoei/rpps` on Docker Hub (tags `X.Y.Z` and `latest`, for
amd64 and arm64): `docker run --rm ghcr.io/anonoei/rpps info`. `docker compose` builds the same image from the `Dockerfile` the
first time (`--build-arg RPPS_VERSION=X.Y.Z` for another release).

| To | Run |
| --- | --- |
| Build or rebuild it | `docker compose build` |
| Move to another release | Change `RPPS_VERSION` (and `PYSDRLIB_SPEC`) in the `Dockerfile`, `docker compose build --pull`, then `docker compose up -d` |
| Move it to a machine without internet | `docker save rpps:release \| ssh HOST docker load` |

The `Dockerfile` installs RPPS 0.11.0 and a pysdrlib of 0.10.0 or later (`PYSDRLIB_SPEC`). An older RPPS needs the pysdrlib it was
made with: 0.10.1 works with pysdrlib before 0.9.
