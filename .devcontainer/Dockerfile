FROM mcr.microsoft.com/devcontainers/python:1-3.11-bookworm

# Remove the obsolete Yarn APT source.
# Yarn is not required for this Python/Java/Nextflow environment.
RUN rm -f \
    /etc/apt/sources.list.d/yarn.list \
    /etc/apt/sources.list.d/yarn.sources
