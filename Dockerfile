FROM rust:1.83-slim AS builder
WORKDIR /app
COPY Cargo.toml ./
COPY src ./src
RUN cargo build --release

FROM debian:bookworm-slim
RUN useradd -r -u 10001 vecwarp
COPY --from=builder /app/target/release/vecwarp /usr/local/bin/vecwarp
EXPOSE 9090
USER vecwarp
ENTRYPOINT ["/usr/local/bin/vecwarp"]
CMD ["consumer", "--listen", "0.0.0.0:9090", "--in-dim", "768", "--out-dim", "384"]
