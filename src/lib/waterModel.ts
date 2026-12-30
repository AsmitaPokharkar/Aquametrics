import type { DailyRecord } from '../data/notebookData';

export interface SyntheticParams {
  nDays: number;
  baseDemandLiters: number;
  startDate: string; // YYYY-MM-DD
  seed: number;
}

export interface ForecastDay {
  date: string;
  dayLabel: string;
  predictedLiters: number;
  expectedTemp: number;
  expectedRainMm: number;
  isWeekend: boolean;
  isHoliday: boolean;
  recommendedHours: number;
  energyKwh: number;
  lowerBound: number;
  upperBound: number;
}

export interface EnergyParams {
  pumpPowerKw: number;
  pumpRateLph: number;
  fixedHoursPerDay: number;
  co2FactorKgPerKwh: number;
  zones: number;
}

export interface EnergySummary {
  days: number;
  totalDemandLiters: number;
  avgDailyDemandLiters: number;
  baselineEnergyKwh: number;
  optimizedHours: number;
  optimizedEnergyKwh: number;
  savingsKwh: number;
  savingsPercent: number;
  co2AvoidedKg: number;
  annualSavingsKwh: number;
  annualCo2AvoidedKg: number;
}

export interface PumpingRecommendation {
  horizonDays: number;
  nextDayDemandLiters: number;
  totalHorizonDemandLiters: number;
  tankCapacityLiters: number;
  currentTankLevelLiters: number;
  netRequiredLiters: number;
  recommendedHoursToday: number;
  suggestedWindow: string;
  status: 'normal' | 'peak' | 'sufficient';
  message: string;
}

// Exact factors ported from the Python notebook
export function seasonalFactor(month: number): number {
  if (month === 6 || month === 7 || month === 8) return 1.2;
  if (month === 12 || month === 1 || month === 2) return 0.9;
  return 1.0;
}

export function weekdayFactor(dayOfWeek: number): number {
  // 0 = Monday ... 6 = Sunday (matches Python datetime.weekday())
  return dayOfWeek >= 5 ? 0.9 : 1.0;
}

export function holidayFactor(isHoliday: boolean): number {
  return isHoliday ? 0.6 : 1.0;
}

export function weatherEffect(temp: number, rainMm: number): number {
  let effect = 1.0;
  if (temp > 25) {
    effect += 0.01 * (temp - 25);
  }
  if (rainMm > 0) {
    effect *= 0.9;
  }
  return effect;
}

export function isCampusHoliday(month: number, day: number): boolean {
  // Matches notebook holidays: New Year (Jan 1) and Republic Day (Jan 26)
  return (month === 1 && day === 1) || (month === 1 && day === 26);
}

// Deterministic PRNG (Mulberry32) so synthetic datasets are reproducible
function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomNormal(rng: () => number, mean: number, std: number): number {
  const u1 = Math.max(1e-10, rng());
  const u2 = rng();
  const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  return mean + z * std;
}

function toPythonWeekday(jsDay: number): number {
  // JS: 0=Sun..6=Sat -> Python: 0=Mon..6=Sun
  return (jsDay + 6) % 7;
}

function formatIsoDate(d: Date): string {
  const y = d.getUTCFullYear();
  const m = String(d.getUTCMonth() + 1).padStart(2, '0');
  const day = String(d.getUTCDate()).padStart(2, '0');
  return `${y}-${m}-${day}`;
}

export function formatShortDate(isoDate: string): string {
  const [y, m, d] = isoDate.split('-').map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d));
  return dt.toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' });
}

export function getDayName(dayOfWeek: number): string {
  const names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
  return names[dayOfWeek] ?? '';
}

export function generateSyntheticDataset(params: SyntheticParams): DailyRecord[] {
  const rng = createRng(params.seed);
  const [y, m, d] = params.startDate.split('-').map(Number);
  const baseDate = new Date(Date.UTC(y, m - 1, d));
  const records: DailyRecord[] = [];

  for (let i = 0; i < params.nDays; i++) {
    const dt = new Date(baseDate.getTime() + i * 86400000);
    const month = dt.getUTCMonth() + 1;
    const day = dt.getUTCDate();
    const dayOfWeek = toPythonWeekday(dt.getUTCDay());
    const holiday = isCampusHoliday(month, day);

    const tempMean = 25 + 8 * Math.sin((2 * Math.PI * (month - 1)) / 12);
    const temp = randomNormal(rng, tempMean, 4);
    const rainfall = rng() < 0.3 ? -Math.log(Math.max(1e-10, 1 - rng())) * 5 : 0;

    let demand = params.baseDemandLiters;
    demand *= seasonalFactor(month);
    demand *= weekdayFactor(dayOfWeek);
    demand *= holidayFactor(holiday);
    demand *= weatherEffect(temp, rainfall);
    demand *= randomNormal(rng, 1, 0.05);

    records.push({
      date: formatIsoDate(dt),
      demandLiters: Math.max(0, Math.trunc(demand)),
      temperature: Math.round(temp * 10) / 10,
      rainfallMm: Math.round(rainfall * 10) / 10,
      isHoliday: holiday ? 1 : 0,
      dayOfWeek,
      month,
    });
  }

  return records;
}

/**
 * Generates a 1..7 day demand forecast grounded in the recent lookback window
 * and the notebook's seasonal, weekday, holiday, and weather relationships.
 */
export function forecastDemandHorizon(
  records: DailyRecord[],
  horizonDays: number,
  lookbackDays: number,
  pumpRateLph: number,
  pumpPowerKw: number,
  maeReference: number,
  tempOffsetC = 0
): ForecastDay[] {
  if (records.length === 0) return [];

  const windowSlice = records.slice(-Math.min(lookbackDays, records.length));
  const lastRecord = records[records.length - 1];
  const [y, m, d] = lastRecord.date.split('-').map(Number);
  const lastDate = new Date(Date.UTC(y, m - 1, d));

  // Normalize the recent window back to a baseline by stripping calendar/weather effects
  const normalizedValues = windowSlice.map((rec) => {
    const rain = rec.rainfallMm ?? 0;
    const denom =
      seasonalFactor(rec.month) *
      weekdayFactor(rec.dayOfWeek) *
      holidayFactor(rec.isHoliday === 1) *
      weatherEffect(rec.temperature, rain);
    return denom > 0 ? rec.demandLiters / denom : rec.demandLiters;
  });

  const normalizedBase =
    normalizedValues.reduce((sum, v) => sum + v, 0) / normalizedValues.length;

  const avgRecentTemp =
    windowSlice.reduce((sum, r) => sum + r.temperature, 0) / windowSlice.length;

  const forecasts: ForecastDay[] = [];
  for (let h = 1; h <= horizonDays; h++) {
    const dt = new Date(lastDate.getTime() + h * 86400000);
    const iso = formatIsoDate(dt);
    const month = dt.getUTCMonth() + 1;
    const day = dt.getUTCDate();
    const dayOfWeek = toPythonWeekday(dt.getUTCDay());
    const holiday = isCampusHoliday(month, day);

    // Gentle seasonal temperature drift relative to recent window
    const seasonalDelta =
      8 * Math.sin((2 * Math.PI * (month - 1)) / 12) -
      8 * Math.sin((2 * Math.PI * (lastRecord.month - 1)) / 12);
    const expectedTemp = Math.round((avgRecentTemp + seasonalDelta * 0.35 + tempOffsetC) * 10) / 10;
    const expectedRainMm = 0;

    const predicted =
      normalizedBase *
      seasonalFactor(month) *
      weekdayFactor(dayOfWeek) *
      holidayFactor(holiday) *
      weatherEffect(expectedTemp, expectedRainMm);

    const roundedPred = Math.round(Math.max(0, predicted));
    const hours = roundedPred / Math.max(1, pumpRateLph);
    const band = Math.round(maeReference * (1 + (h - 1) * 0.08));

    forecasts.push({
      date: iso,
      dayLabel: formatShortDate(iso),
      predictedLiters: roundedPred,
      expectedTemp,
      expectedRainMm,
      isWeekend: dayOfWeek >= 5,
      isHoliday: holiday,
      recommendedHours: Math.round(hours * 100) / 100,
      energyKwh: Math.round(hours * pumpPowerKw * 10) / 10,
      lowerBound: Math.max(0, roundedPred - band),
      upperBound: roundedPred + band,
    });
  }

  return forecasts;
}

export function calculateEnergySummary(
  records: DailyRecord[],
  params: EnergyParams
): EnergySummary {
  const days = records.length;
  const zoneDemand = records.reduce((sum, r) => sum + r.demandLiters, 0);
  const totalDemandLiters = zoneDemand * params.zones;
  const avgDailyDemandLiters = days > 0 ? totalDemandLiters / days : 0;

  const baselineEnergyKwh = params.fixedHoursPerDay * days * params.pumpPowerKw * params.zones;
  const optimizedHours = totalDemandLiters / Math.max(1, params.pumpRateLph);
  const optimizedEnergyKwh = optimizedHours * params.pumpPowerKw;
  const savingsKwh = baselineEnergyKwh - optimizedEnergyKwh;
  const savingsPercent = baselineEnergyKwh > 0 ? (savingsKwh / baselineEnergyKwh) * 100 : 0;
  const co2AvoidedKg = savingsKwh * params.co2FactorKgPerKwh;

  // Extrapolated to a 300-day academic year as described in the project report
  const scaleFactor = days > 0 ? 300 / days : 0;

  return {
    days,
    totalDemandLiters,
    avgDailyDemandLiters,
    baselineEnergyKwh,
    optimizedHours,
    optimizedEnergyKwh,
    savingsKwh,
    savingsPercent,
    co2AvoidedKg,
    annualSavingsKwh: savingsKwh * scaleFactor,
    annualCo2AvoidedKg: co2AvoidedKg * scaleFactor,
  };
}

export function buildPumpingRecommendation(
  forecasts: ForecastDay[],
  tankCapacityLiters: number,
  currentTankPercent: number,
  pumpRateLph: number,
  fixedHoursPerDay: number
): PumpingRecommendation {
  const currentTankLevelLiters = Math.round((tankCapacityLiters * currentTankPercent) / 100);
  const nextDayDemandLiters = forecasts[0]?.predictedLiters ?? 0;
  const totalHorizonDemandLiters = forecasts.reduce((sum, f) => sum + f.predictedLiters, 0);

  // Maintain a 15% safety buffer above tomorrow's demand, capped at tank capacity
  const targetReserve = Math.min(tankCapacityLiters, Math.round(nextDayDemandLiters * 1.1));
  const netRequiredLiters = Math.max(0, targetReserve - currentTankLevelLiters);
  const recommendedHoursToday = netRequiredLiters / Math.max(1, pumpRateLph);

  const startHour = 5; // Early-morning off-peak campus pumping start (05:00)
  const endMinutesTotal = Math.round((startHour + recommendedHoursToday) * 60);
  const endH = Math.floor(endMinutesTotal / 60) % 24;
  const endM = endMinutesTotal % 60;
  const suggestedWindow =
    recommendedHoursToday <= 0.05
      ? 'No pumping required today'
      : `05:00 – ${String(endH).padStart(2, '0')}:${String(endM).padStart(2, '0')}`;

  const deltaFromFixed = fixedHoursPerDay - recommendedHoursToday;

  if (netRequiredLiters === 0) {
    return {
      horizonDays: forecasts.length,
      nextDayDemandLiters,
      totalHorizonDemandLiters,
      tankCapacityLiters,
      currentTankLevelLiters,
      netRequiredLiters,
      recommendedHoursToday: 0,
      suggestedWindow,
      status: 'sufficient',
      message: `Current tank reserve (${currentTankLevelLiters.toLocaleString()} L) already covers next-day demand plus safety buffer. Hold pumping to save ${(fixedHoursPerDay * 10).toFixed(0)} kWh.`,
    };
  }

  if (recommendedHoursToday > fixedHoursPerDay) {
    return {
      horizonDays: forecasts.length,
      nextDayDemandLiters,
      totalHorizonDemandLiters,
      tankCapacityLiters,
      currentTankLevelLiters,
      netRequiredLiters,
      recommendedHoursToday: Math.round(recommendedHoursToday * 100) / 100,
      suggestedWindow,
      status: 'peak',
      message: `High demand or low starting reserve detected. Extend pumping by ${Math.abs(deltaFromFixed).toFixed(2)} hrs beyond the ${fixedHoursPerDay} hr fixed schedule to avoid shortages.`,
    };
  }

  return {
    horizonDays: forecasts.length,
    nextDayDemandLiters,
    totalHorizonDemandLiters,
    tankCapacityLiters,
    currentTankLevelLiters,
    netRequiredLiters,
    recommendedHoursToday: Math.round(recommendedHoursToday * 100) / 100,
    suggestedWindow,
    status: 'normal',
    message: `Run pump for ${recommendedHoursToday.toFixed(2)} hrs (${deltaFromFixed.toFixed(2)} hrs less than fixed schedule) to replenish ${netRequiredLiters.toLocaleString()} L and prevent overflow.`,
  };
}

export function buildErrorHistogram(errors: number[], binCount = 10): { range: string; count: number; midpoint: number }[] {
  if (errors.length === 0) return [];
  const min = Math.min(...errors);
  const max = Math.max(...errors);
  const span = Math.max(1, max - min);
  const width = span / binCount;

  const bins = Array.from({ length: binCount }, (_, idx) => {
    const start = min + idx * width;
    const end = start + width;
    return {
      range: `${Math.round(start / 100) / 10}k`,
      count: 0,
      midpoint: (start + end) / 2,
    };
  });

  for (const e of errors) {
    const idx = Math.min(binCount - 1, Math.max(0, Math.floor((e - min) / width)));
    bins[idx].count += 1;
  }

  return bins;
}

export function exportRecordsToCsv(records: DailyRecord[]): string {
  const header = 'date,demand_liters,temperature,rainfall_mm,is_holiday,dayofweek,month';
  const rows = records.map(
    (r) =>
      `${r.date},${r.demandLiters},${r.temperature},${r.rainfallMm ?? ''},${r.isHoliday},${r.dayOfWeek},${r.month}`
  );
  return [header, ...rows].join('\n');
}
