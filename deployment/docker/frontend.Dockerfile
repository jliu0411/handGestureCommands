FROM node:22-alpine AS build

WORKDIR /app
COPY frontend/package*.json frontend/
RUN npm --prefix frontend ci

COPY gesture_config.json ./
COPY frontend/ frontend/
ENV VITE_API_URL=/api
RUN npm --prefix frontend run build

FROM nginx:1.28-alpine

COPY deployment/docker/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/frontend/dist/ /usr/share/nginx/html/
