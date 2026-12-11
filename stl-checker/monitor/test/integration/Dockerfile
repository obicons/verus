# Python sensors + test driver for the monitor integration test.
FROM python:3.12-slim
RUN pip install --no-cache-dir grpcio==1.76.0 grpcio-tools==1.76.0 protobuf
WORKDIR /it
COPY proto /it/proto
RUN python -m grpc_tools.protoc -Iproto --python_out=. --grpc_python_out=. \
      proto/stlmonitor/v1/registration.proto proto/stlmonitor/v1/sensor.proto
COPY test/integration/driver.py /it/
ENTRYPOINT ["python", "-u", "driver.py"]
