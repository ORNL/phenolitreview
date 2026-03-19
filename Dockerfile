FROM ubuntu:24.04 as prequisites
ARG USERNAME=ubuntu

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
ENV INSTALL_DIR=/literature-review
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get full-upgrade -y && \
    apt-get install -y jq python3 python3-pip python3.12-venv && \
    apt-get autoremove -y && \
    apt-get clean && \
    mkdir -p $INSTALL_DIR $VIRTUAL_ENV && \
    useradd -ms /bin/bash $USERNAME || echo "User $USERNAME already exists" && \
    chown -R $USERNAME:$USERNAME $VIRTUAL_ENV $INSTALL_DIR && \
    chmod -R ug+rwX $INSTALL_DIR

FROM prequisites as prediction
USER $USERNAME
# Install the application dependencies
WORKDIR $INSTALL_DIR/
RUN mkdir -p input_texts.dir
COPY --chown=$USERNAME:$USERNAME src ./src
RUN python3 -m venv $VIRTUAL_ENV && \
    python3 -m pip install --no-cache-dir ./src

EXPOSE 3004
ENTRYPOINT ["phenolitreview"]
CMD []

FROM prediction as trainer
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
ENV DEBIAN_FRONTEND=noninteractive
ARG USERNAME=ubuntu
USER $USERNAME
WORKDIR $INSTALL_DIR/
RUN python3 -m pip install --no-cache-dir ./src[training]
