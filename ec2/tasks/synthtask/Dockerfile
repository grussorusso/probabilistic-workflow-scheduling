# Static build of the native kernel; same binary (generic x86-64) on every
# VM type, so speed differences come from the hardware only.
FROM public.ecr.aws/docker/library/alpine:3.20 AS build
RUN apk add --no-cache build-base
COPY synthtask.c /src/
RUN gcc -O2 -Wall -Wextra -march=x86-64 -static -pthread -o /synthtask /src/synthtask.c

FROM public.ecr.aws/docker/library/alpine:3.20
COPY --from=build /synthtask /usr/local/bin/synthtask
ENTRYPOINT ["/usr/local/bin/synthtask"]
