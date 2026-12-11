# Builds the STL monitor (Lean 4 + lean-grpc) and runs its tests.
#
#   docker build -f docker/Dockerfile -t stl-monitor .
#   docker run --rm -p 50051:50051 -v "$PWD/config.yaml:/etc/stl/config.yaml:ro" stl-monitor \
#     --listen-address 0.0.0.0:50051 --configuration-file /etc/stl/config.yaml --period 30
FROM ubuntu:24.04 AS deps

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl git build-essential pkg-config libssl-dev \
 && rm -rf /var/lib/apt/lists/*

ENV ELAN_HOME=/opt/elan PATH=/opt/elan/bin:$PATH
RUN curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
      | sh -s -- -y --no-modify-path --default-toolchain none

WORKDIR /src

# Fetch and build dependencies in their own layer so source edits don't
# rebuild them.
COPY lean-toolchain lakefile.toml lake-manifest.json ./
RUN lake build Grpc Proto +L4YAML.Schema.Api +L4YAML.Schema.Deriving

FROM deps AS build
COPY . .
RUN lake build monitor && lake test

FROM ubuntu:24.04
RUN apt-get update \
 && apt-get install -y --no-install-recommends libssl3t64 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/.lake/build/bin/monitor /usr/local/bin/stl-monitor
# Conventional location for the configuration file (mount or copy it here).
RUN mkdir -p /etc/stl
EXPOSE 50051
ENTRYPOINT ["stl-monitor"]
