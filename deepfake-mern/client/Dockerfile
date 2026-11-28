FROM node:20-bookworm-slim

WORKDIR /app

COPY deepfake-mern/client/package*.json ./
RUN npm install

COPY deepfake-mern/client ./

EXPOSE 5173

CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]
