import express from "express";
import path from "path";
import axios from "axios";
import { createServer as createViteServer } from "vite";

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json());

  // Proxy Binance API to avoid CORS
  app.get("/api/klines", async (req, res) => {
    try {
      const { symbol, interval, startTime, endTime, limit } = req.query;
      const response = await axios.get("https://api.binance.us/api/v3/klines", {
        params: { symbol, interval, startTime, endTime, limit },
      });
      res.json(response.data);
    } catch (error: any) {
      console.error("Error calling Binance API:", error?.response?.data || error.message);
      res.status(500).json({ msg: "Failed to fetch data from Binance API" });
    }
  });

  // Vite middleware for development
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get('*all', (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
