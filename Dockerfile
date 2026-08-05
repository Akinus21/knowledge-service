FROM rust:1-slim-bookworm AS build
WORKDIR /app
RUN apt-get update && apt-get install -y pkg-config libssl-dev && rm -rf /var/lib/apt/lists/*
COPY Cargo.toml ./
COPY src ./src
RUN cargo build --release

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y \
    ca-certificates \
    libreoffice \
    poppler-utils \
    fonts-dejavu \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /app/target/release/knowledge-service /usr/local/bin/knowledge-service
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/knowledge-service"]
