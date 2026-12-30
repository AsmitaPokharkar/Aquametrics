export interface DailyRecord {
  date: string;
  demandLiters: number;
  temperature: number;
  rainfallMm: number | null;
  isHoliday: number;
  dayOfWeek: number; // 0 = Monday ... 6 = Sunday
  month: number; // 1 ... 12
}

export interface TestPrediction {
  date: string;
  actual: number;
  predicted: number;
  error: number;
}

export interface TrainingEpoch {
  epoch: number;
  loss: number;
  valLoss: number;
}

export const NOTEBOOK_METADATA = {
  zoneName: 'Hostel A',
  sourceFile: 'Al-Based Water Demand Forecasting for Campus Operations.ipynb',
  nDays: 100,
  startDate: '2026-01-01',
  endDate: '2026-04-10',
  baseDemandLiters: 50000,
  lookbackDays: 7,
  trainSplitRatio: 0.8,
  trainSamples: 73,
  testSamples: 13,
  totalParams: 18241,
  bestEpoch: 6,
  earlyStoppingPatience: 10,
  metrics: {
    mae: 2448.86,
    rmse: 3325.4,
    r2: -0.46,
  },
  energyDefaults: {
    pumpPowerKw: 10,
    pumpRateLph: 20000,
    fixedHoursPerDay: 3,
    co2FactorKgPerKwh: 0.8,
    baselineEnergyKwh: 3000,
    optimizedEnergyKwh: 2317,
    savingsKwh: 683,
    savingsPercent: 22.8,
    co2AvoidedKg: 547,
  },
} as const;

export const NOTEBOOK_RECORDS: DailyRecord[] = [
  {
    "date": "2026-01-01",
    "demandLiters": 27346,
    "temperature": 27.0,
    "rainfallMm": 0.0,
    "isHoliday": 1,
    "dayOfWeek": 3,
    "month": 1
  },
  {
    "date": "2026-01-02",
    "demandLiters": 41145,
    "temperature": 20.6,
    "rainfallMm": 0.3,
    "isHoliday": 0,
    "dayOfWeek": 4,
    "month": 1
  },
  {
    "date": "2026-01-03",
    "demandLiters": 43021,
    "temperature": 26.1,
    "rainfallMm": 0.0,
    "isHoliday": 0,
    "dayOfWeek": 5,
    "month": 1
  },
  {
    "date": "2026-01-04",
    "demandLiters": 37438,
    "temperature": 23.1,
    "rainfallMm": 1.0,
    "isHoliday": 0,
    "dayOfWeek": 6,
    "month": 1
  },
  {
    "date": "2026-01-05",
    "demandLiters": 41088,
    "temperature": 26.0,
    "rainfallMm": 0.0,
    "isHoliday": 0,
    "dayOfWeek": 0,
    "month": 1
  },
  {
    "date": "2026-01-06",
    "demandLiters": 38636,
    "temperature": 28.3,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 1,
    "month": 1
  },
  {
    "date": "2026-01-07",
    "demandLiters": 40185,
    "temperature": 22.2,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 2,
    "month": 1
  },
  {
    "date": "2026-01-08",
    "demandLiters": 41907,
    "temperature": 25.3,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 3,
    "month": 1
  },
  {
    "date": "2026-01-09",
    "demandLiters": 39649,
    "temperature": 25.5,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 4,
    "month": 1
  },
  {
    "date": "2026-01-10",
    "demandLiters": 38176,
    "temperature": 22.6,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 5,
    "month": 1
  },
  {
    "date": "2026-01-11",
    "demandLiters": 40172,
    "temperature": 20.9,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 6,
    "month": 1
  },
  {
    "date": "2026-01-12",
    "demandLiters": 43643,
    "temperature": 28.3,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 0,
    "month": 1
  },
  {
    "date": "2026-01-13",
    "demandLiters": 47686,
    "temperature": 36.1,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 1,
    "month": 1
  },
  {
    "date": "2026-01-14",
    "demandLiters": 47394,
    "temperature": 25.9,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 2,
    "month": 1
  },
  {
    "date": "2026-01-15",
    "demandLiters": 44322,
    "temperature": 24.5,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 3,
    "month": 1
  },
  {
    "date": "2026-01-16",
    "demandLiters": 45144,
    "temperature": 28.1,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 4,
    "month": 1
  },
  {
    "date": "2026-01-17",
    "demandLiters": 33693,
    "temperature": 26.4,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 5,
    "month": 1
  },
  {
    "date": "2026-01-18",
    "demandLiters": 37564,
    "temperature": 22.3,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 6,
    "month": 1
  },
  {
    "date": "2026-01-19",
    "demandLiters": 49037,
    "temperature": 29.1,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 0,
    "month": 1
  },
  {
    "date": "2026-01-20",
    "demandLiters": 39237,
    "temperature": 24.2,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 1,
    "month": 1
  },
  {
    "date": "2026-01-21",
    "demandLiters": 42726,
    "temperature": 19.0,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 2,
    "month": 1
  },
  {
    "date": "2026-01-22",
    "demandLiters": 45007,
    "temperature": 29.7,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 3,
    "month": 1
  },
  {
    "date": "2026-01-23",
    "demandLiters": 42532,
    "temperature": 24.7,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 4,
    "month": 1
  },
  {
    "date": "2026-01-24",
    "demandLiters": 44245,
    "temperature": 26.4,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 5,
    "month": 1
  },
  {
    "date": "2026-01-25",
    "demandLiters": 43847,
    "temperature": 38.5,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 6,
    "month": 1
  },
  {
    "date": "2026-01-26",
    "demandLiters": 26688,
    "temperature": 25.3,
    "rainfallMm": null,
    "isHoliday": 1,
    "dayOfWeek": 0,
    "month": 1
  },
  {
    "date": "2026-01-27",
    "demandLiters": 42003,
    "temperature": 28.6,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 1,
    "month": 1
  },
  {
    "date": "2026-01-28",
    "demandLiters": 42006,
    "temperature": 21.8,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 2,
    "month": 1
  },
  {
    "date": "2026-01-29",
    "demandLiters": 48560,
    "temperature": 27.0,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 3,
    "month": 1
  },
  {
    "date": "2026-01-30",
    "demandLiters": 46154,
    "temperature": 22.9,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 4,
    "month": 1
  },
  {
    "date": "2026-01-31",
    "demandLiters": 43097,
    "temperature": 30.5,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 5,
    "month": 1
  },
  {
    "date": "2026-02-01",
    "demandLiters": 36280,
    "temperature": 26.2,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 6,
    "month": 2
  },
  {
    "date": "2026-02-02",
    "demandLiters": 43155,
    "temperature": 30.2,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 0,
    "month": 2
  },
  {
    "date": "2026-02-03",
    "demandLiters": 39648,
    "temperature": 23.3,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 1,
    "month": 2
  },
  {
    "date": "2026-02-04",
    "demandLiters": 47449,
    "temperature": 28.4,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 2,
    "month": 2
  },
  {
    "date": "2026-02-05",
    "demandLiters": 48268,
    "temperature": 25.2,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 3,
    "month": 2
  },
  {
    "date": "2026-02-06",
    "demandLiters": 40446,
    "temperature": 21.3,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 4,
    "month": 2
  },
  {
    "date": "2026-02-07",
    "demandLiters": 42675,
    "temperature": 29.2,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 5,
    "month": 2
  },
  {
    "date": "2026-02-08",
    "demandLiters": 38194,
    "temperature": 28.2,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 6,
    "month": 2
  },
  {
    "date": "2026-02-09",
    "demandLiters": 45624,
    "temperature": 33.6,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 0,
    "month": 2
  },
  {
    "date": "2026-02-10",
    "demandLiters": 45867,
    "temperature": 34.6,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 1,
    "month": 2
  },
  {
    "date": "2026-02-11",
    "demandLiters": 45388,
    "temperature": 25.5,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 2,
    "month": 2
  },
  {
    "date": "2026-02-12",
    "demandLiters": 39368,
    "temperature": 25.0,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 3,
    "month": 2
  },
  {
    "date": "2026-02-13",
    "demandLiters": 45154,
    "temperature": 22.8,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 4,
    "month": 2
  },
  {
    "date": "2026-02-14",
    "demandLiters": 41022,
    "temperature": 31.1,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 5,
    "month": 2
  },
  {
    "date": "2026-02-15",
    "demandLiters": 40193,
    "temperature": 25.9,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 6,
    "month": 2
  },
  {
    "date": "2026-02-16",
    "demandLiters": 47441,
    "temperature": 27.6,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 0,
    "month": 2
  },
  {
    "date": "2026-02-17",
    "demandLiters": 50294,
    "temperature": 29.9,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 1,
    "month": 2
  },
  {
    "date": "2026-02-18",
    "demandLiters": 45740,
    "temperature": 27.7,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 2,
    "month": 2
  },
  {
    "date": "2026-02-19",
    "demandLiters": 49115,
    "temperature": 30.0,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 3,
    "month": 2
  },
  {
    "date": "2026-02-20",
    "demandLiters": 47008,
    "temperature": 34.2,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 4,
    "month": 2
  },
  {
    "date": "2026-02-21",
    "demandLiters": 43262,
    "temperature": 30.0,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 5,
    "month": 2
  },
  {
    "date": "2026-02-22",
    "demandLiters": 39858,
    "temperature": 29.9,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 6,
    "month": 2
  },
  {
    "date": "2026-02-23",
    "demandLiters": 44248,
    "temperature": 29.7,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 0,
    "month": 2
  },
  {
    "date": "2026-02-24",
    "demandLiters": 46477,
    "temperature": 24.2,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 1,
    "month": 2
  },
  {
    "date": "2026-02-25",
    "demandLiters": 42879,
    "temperature": 26.0,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 2,
    "month": 2
  },
  {
    "date": "2026-02-26",
    "demandLiters": 49535,
    "temperature": 32.9,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 3,
    "month": 2
  },
  {
    "date": "2026-02-27",
    "demandLiters": 45568,
    "temperature": 25.5,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 4,
    "month": 2
  },
  {
    "date": "2026-02-28",
    "demandLiters": 39019,
    "temperature": 25.4,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 5,
    "month": 2
  },
  {
    "date": "2026-03-01",
    "demandLiters": 49103,
    "temperature": 35.4,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 6,
    "month": 3
  },
  {
    "date": "2026-03-02",
    "demandLiters": 57377,
    "temperature": 32.0,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 0,
    "month": 3
  },
  {
    "date": "2026-03-03",
    "demandLiters": 50563,
    "temperature": 26.3,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 1,
    "month": 3
  },
  {
    "date": "2026-03-04",
    "demandLiters": 52560,
    "temperature": 27.6,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 2,
    "month": 3
  },
  {
    "date": "2026-03-05",
    "demandLiters": 55185,
    "temperature": 31.4,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 3,
    "month": 3
  },
  {
    "date": "2026-03-06",
    "demandLiters": 47849,
    "temperature": 28.5,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 4,
    "month": 3
  },
  {
    "date": "2026-03-07",
    "demandLiters": 45259,
    "temperature": 28.2,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 5,
    "month": 3
  },
  {
    "date": "2026-03-08",
    "demandLiters": 49362,
    "temperature": 32.6,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 6,
    "month": 3
  },
  {
    "date": "2026-03-09",
    "demandLiters": 51744,
    "temperature": 32.9,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 0,
    "month": 3
  },
  {
    "date": "2026-03-10",
    "demandLiters": 50518,
    "temperature": 32.2,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 1,
    "month": 3
  },
  {
    "date": "2026-03-11",
    "demandLiters": 58152,
    "temperature": 35.4,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 2,
    "month": 3
  },
  {
    "date": "2026-03-12",
    "demandLiters": 48330,
    "temperature": 26.4,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 3,
    "month": 3
  },
  {
    "date": "2026-03-13",
    "demandLiters": 54768,
    "temperature": 33.1,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 4,
    "month": 3
  },
  {
    "date": "2026-03-14",
    "demandLiters": 58492,
    "temperature": 34.0,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 5,
    "month": 3
  },
  {
    "date": "2026-03-15",
    "demandLiters": 53009,
    "temperature": 37.3,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 6,
    "month": 3
  },
  {
    "date": "2026-03-16",
    "demandLiters": 54838,
    "temperature": 30.7,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 0,
    "month": 3
  },
  {
    "date": "2026-03-17",
    "demandLiters": 46342,
    "temperature": 32.6,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 1,
    "month": 3
  },
  {
    "date": "2026-03-18",
    "demandLiters": 50893,
    "temperature": 24.8,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 2,
    "month": 3
  },
  {
    "date": "2026-03-19",
    "demandLiters": 49841,
    "temperature": 30.0,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 3,
    "month": 3
  },
  {
    "date": "2026-03-20",
    "demandLiters": 53801,
    "temperature": 29.1,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 4,
    "month": 3
  },
  {
    "date": "2026-03-21",
    "demandLiters": 57249,
    "temperature": 41.5,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 5,
    "month": 3
  },
  {
    "date": "2026-03-22",
    "demandLiters": 45419,
    "temperature": 23.8,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 6,
    "month": 3
  },
  {
    "date": "2026-03-23",
    "demandLiters": 43368,
    "temperature": 30.2,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 0,
    "month": 3
  },
  {
    "date": "2026-03-24",
    "demandLiters": 50609,
    "temperature": 28.8,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 1,
    "month": 3
  },
  {
    "date": "2026-03-25",
    "demandLiters": 49738,
    "temperature": 33.2,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 2,
    "month": 3
  },
  {
    "date": "2026-03-26",
    "demandLiters": 53280,
    "temperature": 26.9,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 3,
    "month": 3
  },
  {
    "date": "2026-03-27",
    "demandLiters": 58695,
    "temperature": 33.4,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 4,
    "month": 3
  },
  {
    "date": "2026-03-28",
    "demandLiters": 44284,
    "temperature": 25.9,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 5,
    "month": 3
  },
  {
    "date": "2026-03-29",
    "demandLiters": 46938,
    "temperature": 31.0,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 6,
    "month": 3
  },
  {
    "date": "2026-03-30",
    "demandLiters": 50606,
    "temperature": 26.7,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 0,
    "month": 3
  },
  {
    "date": "2026-03-31",
    "demandLiters": 52672,
    "temperature": 38.5,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 1,
    "month": 3
  },
  {
    "date": "2026-04-01",
    "demandLiters": 52491,
    "temperature": 32.5,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 2,
    "month": 4
  },
  {
    "date": "2026-04-02",
    "demandLiters": 56355,
    "temperature": 37.7,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 3,
    "month": 4
  },
  {
    "date": "2026-04-03",
    "demandLiters": 53758,
    "temperature": 32.2,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 4,
    "month": 4
  },
  {
    "date": "2026-04-04",
    "demandLiters": 50420,
    "temperature": 33.5,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 5,
    "month": 4
  },
  {
    "date": "2026-04-05",
    "demandLiters": 52506,
    "temperature": 30.5,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 6,
    "month": 4
  },
  {
    "date": "2026-04-06",
    "demandLiters": 55275,
    "temperature": 32.4,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 0,
    "month": 4
  },
  {
    "date": "2026-04-07",
    "demandLiters": 53577,
    "temperature": 31.1,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 1,
    "month": 4
  },
  {
    "date": "2026-04-08",
    "demandLiters": 49558,
    "temperature": 30.6,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 2,
    "month": 4
  },
  {
    "date": "2026-04-09",
    "demandLiters": 56656,
    "temperature": 36.6,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 3,
    "month": 4
  },
  {
    "date": "2026-04-10",
    "demandLiters": 49547,
    "temperature": 30.5,
    "rainfallMm": null,
    "isHoliday": 0,
    "dayOfWeek": 4,
    "month": 4
  }
];

export const NOTEBOOK_TEST_PREDICTIONS: TestPrediction[] = [
  {
    "date": "2026-03-29",
    "actual": 46938.0,
    "predicted": 50552.8,
    "error": -3614.8
  },
  {
    "date": "2026-03-30",
    "actual": 50606.0,
    "predicted": 51340.87,
    "error": -734.87
  },
  {
    "date": "2026-03-31",
    "actual": 52672.0,
    "predicted": 52138.25,
    "error": 533.75
  },
  {
    "date": "2026-04-01",
    "actual": 52491.0,
    "predicted": 52425.62,
    "error": 65.38
  },
  {
    "date": "2026-04-02",
    "actual": 56355.0,
    "predicted": 53171.81,
    "error": 3183.19
  },
  {
    "date": "2026-04-03",
    "actual": 53758.0,
    "predicted": 54131.48,
    "error": -373.48
  },
  {
    "date": "2026-04-04",
    "actual": 50420.0,
    "predicted": 54324.74,
    "error": -3904.74
  },
  {
    "date": "2026-04-05",
    "actual": 52506.0,
    "predicted": 55034.27,
    "error": -2528.27
  },
  {
    "date": "2026-04-06",
    "actual": 55275.0,
    "predicted": 55485.41,
    "error": -210.41
  },
  {
    "date": "2026-04-07",
    "actual": 53577.0,
    "predicted": 56733.08,
    "error": -3156.08
  },
  {
    "date": "2026-04-08",
    "actual": 49558.0,
    "predicted": 56431.2,
    "error": -6873.2
  },
  {
    "date": "2026-04-09",
    "actual": 56656.0,
    "predicted": 56372.7,
    "error": 283.3
  },
  {
    "date": "2026-04-10",
    "actual": 49547.0,
    "predicted": 55920.68,
    "error": -6373.68
  }
];

export const NOTEBOOK_TRAINING_HISTORY: TrainingEpoch[] = [
  {
    "epoch": 1,
    "loss": 0.1907,
    "valLoss": 0.1803
  },
  {
    "epoch": 2,
    "loss": 0.0774,
    "valLoss": 0.0425
  },
  {
    "epoch": 3,
    "loss": 0.0324,
    "valLoss": 0.021
  },
  {
    "epoch": 4,
    "loss": 0.0358,
    "valLoss": 0.0418
  },
  {
    "epoch": 5,
    "loss": 0.0364,
    "valLoss": 0.028
  },
  {
    "epoch": 6,
    "loss": 0.0269,
    "valLoss": 0.0167
  },
  {
    "epoch": 7,
    "loss": 0.0237,
    "valLoss": 0.0217
  },
  {
    "epoch": 8,
    "loss": 0.0252,
    "valLoss": 0.027
  },
  {
    "epoch": 9,
    "loss": 0.026,
    "valLoss": 0.0259
  },
  {
    "epoch": 10,
    "loss": 0.0208,
    "valLoss": 0.0212
  },
  {
    "epoch": 11,
    "loss": 0.0237,
    "valLoss": 0.0184
  },
  {
    "epoch": 12,
    "loss": 0.0214,
    "valLoss": 0.0172
  },
  {
    "epoch": 13,
    "loss": 0.0248,
    "valLoss": 0.0169
  },
  {
    "epoch": 14,
    "loss": 0.0222,
    "valLoss": 0.0172
  },
  {
    "epoch": 15,
    "loss": 0.0199,
    "valLoss": 0.0188
  },
  {
    "epoch": 16,
    "loss": 0.0242,
    "valLoss": 0.0198
  }
];
