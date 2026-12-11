FROM python:3.12-slim
RUN pip install --no-cache-dir grpcio==1.76.0 grpcio-tools==1.76.0 protobuf
WORKDIR /sensor
COPY proto /sensor/proto
RUN python -m grpc_tools.protoc -Iproto --python_out=. --grpc_python_out=. \
      proto/stlmonitor/v1/registration.proto proto/stlmonitor/v1/sensor.proto
COPY demo/sensor/sensor.py /sensor/
ENTRYPOINT ["python", "-u", "sensor.py"]
