import axios from 'axios';
import { KlineData } from '../types';

export async function fetchHistoricalData(
  symbol: string,
  interval: string,
  startTime: number,
  endTime: number
): Promise<KlineData[]> {
  // Binance limits klines to 1000 per request.
  // To fetch a large dataset, we'd need to paginate. 
  // For this dashboard MVP, we'll fetch up to 1000 data points in one go.
  
  const response = await axios.get(`/api/klines`, {
    params: {
      symbol,
      interval,
      startTime,
      endTime,
      limit: 1000
    }
  });

  return response.data.map((row: any) => ({
    time: row[0],
    open: parseFloat(row[1]),
    high: parseFloat(row[2]),
    low: parseFloat(row[3]),
    close: parseFloat(row[4]),
    volume: parseFloat(row[5]),
    closeTime: row[6],
    quoteAssetVolume: parseFloat(row[7]),
    numberOfTrades: row[8],
    takerBuyBaseAssetVolume: parseFloat(row[9]),
    takerBuyQuoteAssetVolume: parseFloat(row[10])
  }));
}

export function exportToCSV(data: KlineData[], filename: string) {
  if (!data || data.length === 0) return;

  const headers = [
    'Time',
    'Open',
    'High',
    'Low',
    'Close',
    'Volume',
    'CloseTime',
    'QuoteAssetVolume',
    'NumberOfTrades',
    'TakerBuyBaseAssetVolume',
    'TakerBuyQuoteAssetVolume'
  ];

  const csvContent = [
    headers.join(','),
    ...data.map(row => 
      [
        row.time,
        row.open,
        row.high,
        row.low,
        row.close,
        row.volume,
        row.closeTime,
        row.quoteAssetVolume,
        row.numberOfTrades,
        row.takerBuyBaseAssetVolume,
        row.takerBuyQuoteAssetVolume
      ].join(',')
    )
  ].join('\n');

  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.setAttribute('href', url);
  link.setAttribute('download', filename);
  link.style.visibility = 'hidden';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}

export function exportToJSON(data: KlineData[], filename: string) {
  if (!data || data.length === 0) return;
  const jsonContent = JSON.stringify(data, null, 2);
  const blob = new Blob([jsonContent], { type: 'application/json;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.setAttribute('href', url);
  link.setAttribute('download', filename);
  link.style.visibility = 'hidden';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}
