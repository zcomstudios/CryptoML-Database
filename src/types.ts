export interface KlineData {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  closeTime: number;
  quoteAssetVolume: number;
  numberOfTrades: number;
  takerBuyBaseAssetVolume: number;
  takerBuyQuoteAssetVolume: number;
}

export interface DatasetConfig {
  symbol: string;
  interval: string;
  startDate: string;
  endDate: string;
}

export interface Dataset {
  id: string;
  name: string;
  createdAt: number;
  config: DatasetConfig;
  data: KlineData[];
  rowCount: number;
}
