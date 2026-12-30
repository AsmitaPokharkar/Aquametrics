import {
  ResponsiveContainer,
  ComposedChart,
  Line,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
} from 'recharts';
import { Clock, AlertTriangle, CheckCircle2, Info, CalendarDays, Thermometer } from 'lucide-react';
import type { DailyRecord } from '../data/notebookData';
import type { ForecastDay, PumpingRecommendation } from '../lib/waterModel';
import { formatShortDate } from '../lib/waterModel';

interface ForecastDashboardProps {
  records: DailyRecord[];
  forecasts: ForecastDay[];
  recommendation: PumpingRecommendation;
  horizonDays: number;
  onHorizonChange: (days: number) => void;
  tankCapacity: number;
  onTankCapacityChange: (liters: number) => void;
  currentTankPercent: number;
  onTankPercentChange: (pct: number) => void;
  tempOffsetC: number;
  onTempOffsetChange: (offset: number) => void;
  isNotebookSnapshot: boolean;
  datasetSubtitle?: string;
}

interface ChartPoint {
  label: string;
  date: string;
  historical: number | null;
  forecast: number | null;
  band: [number, number] | null;
}

export function ForecastDashboard({
  records,
  forecasts,
  recommendation,
  horizonDays,
  onHorizonChange,
  tankCapacity,
  onTankCapacityChange,
  currentTankPercent,
  onTankPercentChange,
  tempOffsetC,
  onTempOffsetChange,
  isNotebookSnapshot,
  datasetSubtitle,
}: ForecastDashboardProps) {
  const recentHistory = records.slice(-30);

  const chartData: ChartPoint[] = [
    ...recentHistory.map((r, idx) => ({
      label: formatShortDate(r.date),
      date: r.date,
      historical: r.demandLiters,
      // Connect historical line seamlessly to forecast line
      forecast: idx === recentHistory.length - 1 ? r.demandLiters : null,
      band: null,
    })),
    ...forecasts.map((f) => ({
      label: f.dayLabel,
      date: f.date,
      historical: null,
      forecast: f.predictedLiters,
      band: [f.lowerBound, f.upperBound] as [number, number],
    })),
  ];

  const transitionLabel = recentHistory.length > 0 ? formatShortDate(recentHistory[recentHistory.length - 1].date) : '';

  const StatusIcon =
    recommendation.status === 'peak'
      ? AlertTriangle
      : recommendation.status === 'sufficient'
      ? Info
      : CheckCircle2;

  const statusStyles =
    recommendation.status === 'peak'
      ? 'border-amber-200 bg-amber-50 text-amber-900'
      : recommendation.status === 'sufficient'
      ? 'border-sky-200 bg-sky-50 text-sky-900'
      : 'border-emerald-200 bg-emerald-50 text-emerald-900';

  const statusIconColor =
    recommendation.status === 'peak'
      ? 'text-amber-600'
      : recommendation.status === 'sufficient'
      ? 'text-sky-600'
      : 'text-emerald-600';

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Controls panel replicating ipywidgets */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="text-sm font-semibold text-slate-900">Forecast & Tank Controls</h2>
          <p className="mt-1 text-xs text-slate-500">
            Adjust forecast horizon and overhead tank status to update pumping recommendations.
          </p>

          <div className="mt-5 space-y-5">
            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="horizon-slider" className="font-medium text-slate-700">
                  Forecast Horizon
                </label>
                <span className="font-semibold text-sky-700">
                  {horizonDays} {horizonDays === 1 ? 'day' : 'days'}
                </span>
              </div>
              <input
                id="horizon-slider"
                type="range"
                min={1}
                max={7}
                step={1}
                value={horizonDays}
                onChange={(e) => onHorizonChange(Number(e.target.value))}
                className="mt-2 h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-sky-600"
              />
              <div className="mt-1 flex justify-between text-[11px] text-slate-400">
                <span>1 day</span>
                <span>7 days</span>
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="tank-cap-slider" className="font-medium text-slate-700">
                  Tank Capacity
                </label>
                <span className="font-semibold text-slate-900">
                  {tankCapacity.toLocaleString()} L
                </span>
              </div>
              <input
                id="tank-cap-slider"
                type="range"
                min={30000}
                max={120000}
                step={5000}
                value={tankCapacity}
                onChange={(e) => onTankCapacityChange(Number(e.target.value))}
                className="mt-2 h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-sky-600"
              />
              <div className="mt-1 flex justify-between text-[11px] text-slate-400">
                <span>30,000 L</span>
                <span>120,000 L</span>
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="tank-level-slider" className="font-medium text-slate-700">
                  Current Tank Level
                </label>
                <span className="font-semibold text-slate-900">
                  {currentTankPercent}% ({recommendation.currentTankLevelLiters.toLocaleString()} L)
                </span>
              </div>
              <input
                id="tank-level-slider"
                type="range"
                min={0}
                max={100}
                step={5}
                value={currentTankPercent}
                onChange={(e) => onTankPercentChange(Number(e.target.value))}
                className="mt-2 h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-sky-600"
              />
              <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                <div
                  className="h-full rounded-full bg-sky-500 transition-all duration-200"
                  style={{ width: `${currentTankPercent}%` }}
                />
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="temp-offset-slider" className="font-medium text-slate-700">
                  Weather Scenario (Temp Offset)
                </label>
                <span className="font-semibold text-slate-900">
                  {tempOffsetC > 0 ? `+${tempOffsetC}` : tempOffsetC}°C
                </span>
              </div>
              <input
                id="temp-offset-slider"
                type="range"
                min={-6}
                max={10}
                step={1}
                value={tempOffsetC}
                onChange={(e) => onTempOffsetChange(Number(e.target.value))}
                className="mt-2 h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-amber-500"
              />
              <div className="mt-1 flex justify-between text-[11px] text-slate-400">
                <span>Cooler (-6°C)</span>
                <span>Heatwave (+10°C)</span>
              </div>
            </div>
          </div>

          <div className={`mt-6 rounded-lg border p-3.5 text-xs ${statusStyles}`}>
            <div className="flex items-start gap-2.5">
              <StatusIcon className={`mt-0.5 h-4 w-4 shrink-0 ${statusIconColor}`} />
              <div>
                <p className="font-semibold">Pumping Recommendation</p>
                <p className="mt-1 leading-relaxed">{recommendation.message}</p>
                <div className="mt-2.5 flex items-center gap-1.5 font-medium">
                  <Clock className="h-3.5 w-3.5" />
                  <span>{recommendation.suggestedWindow}</span>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Historical + Forecast Chart */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-2">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Last 30 Days &amp; {horizonDays}-Day Water Demand Forecast
              </h2>
              <p className="mt-0.5 text-xs text-slate-500">
                {datasetSubtitle ??
                  (isNotebookSnapshot
                    ? 'Baseline 100-day water demand snapshot (Jan 1 – Apr 10, 2026) with seasonal & weather projection band.'
                    : 'Synthetic dataset generated in-browser using the notebook factors.')}
              </p>
            </div>
            <div className="text-right text-xs text-slate-500">
              <span>Horizon Total</span>
              <p className="font-semibold text-slate-900">
                {recommendation.totalHorizonDemandLiters.toLocaleString()} L
              </p>
            </div>
          </div>

          <div className="mt-4 h-[340px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={chartData} margin={{ top: 10, right: 16, left: 4, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="label"
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  interval="preserveStartEnd"
                  minTickGap={24}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  tickFormatter={(v) => `${Math.round(v / 1000)}k`}
                  domain={['auto', 'auto']}
                />
                <Tooltip
                  formatter={(value: unknown, name: string) => {
                    if (name === 'Error Band' && Array.isArray(value)) {
                      return [`${Math.round(value[0]).toLocaleString()} – ${Math.round(value[1]).toLocaleString()} L`, name];
                    }
                    if (typeof value === 'number') {
                      return [`${Math.round(value).toLocaleString()} L`, name];
                    }
                    return ['—', name];
                  }}
                  contentStyle={{
                    borderRadius: 8,
                    borderColor: '#cbd5e1',
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                {transitionLabel && (
                  <ReferenceLine
                    x={transitionLabel}
                    stroke="#94a3b8"
                    strokeDasharray="4 4"
                    label={{ value: 'Today', position: 'top', fill: '#64748b', fontSize: 11 }}
                  />
                )}
                <Area
                  type="monotone"
                  dataKey="band"
                  name="Error Band"
                  fill="#bae6fd"
                  stroke="none"
                  fillOpacity={0.45}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="historical"
                  name="Historical Demand"
                  stroke="#0284c7"
                  strokeWidth={2.2}
                  dot={false}
                  connectNulls={false}
                />
                <Line
                  type="monotone"
                  dataKey="forecast"
                  name="Forecasted Demand"
                  stroke="#ea580c"
                  strokeWidth={2.4}
                  strokeDasharray="5 4"
                  dot={{ r: 3.5, fill: '#ea580c' }}
                  connectNulls={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <p className="mt-2 text-[11px] text-slate-400">
            Note: Live browser multi-day forecasts apply the notebook&apos;s normalized seasonal, weekday, holiday, and weather factors to the 7-day lookback window; the exact TensorFlow LSTM test-set predictions are available in the Model Evaluation tab.
          </p>
        </div>
      </div>

      {/* Daily Forecast Schedule Table */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex items-center gap-2">
          <CalendarDays className="h-4 w-4 text-sky-600" />
          <h3 className="text-sm font-semibold text-slate-900">
            Suggested Pumping Schedule ({horizonDays}-Day Horizon)
          </h3>
        </div>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full min-w-[600px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2.5 pr-4 font-medium">Date</th>
                <th className="py-2.5 pr-4 font-medium">Type</th>
                <th className="py-2.5 pr-4 font-medium">Projected Temp</th>
                <th className="py-2.5 pr-4 font-medium text-right">Predicted Demand</th>
                <th className="py-2.5 pr-4 font-medium text-right">Pump Run Time</th>
                <th className="py-2.5 font-medium text-right">Est. Energy</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {forecasts.map((day) => (
                <tr key={day.date} className="hover:bg-slate-50">
                  <td className="py-2.5 pr-4 font-medium text-slate-900">{day.date}</td>
                  <td className="py-2.5 pr-4 text-slate-600">
                    {day.isHoliday ? 'Holiday' : day.isWeekend ? 'Weekend' : 'Weekday'}
                  </td>
                  <td className="py-2.5 pr-4 text-slate-600">
                    <span className="inline-flex items-center gap-1">
                      <Thermometer className="h-3 w-3 text-amber-500" />
                      {day.expectedTemp.toFixed(1)}°C
                    </span>
                  </td>
                  <td className="py-2.5 pr-4 text-right font-medium text-slate-900">
                    {day.predictedLiters.toLocaleString()} L
                  </td>
                  <td className="py-2.5 pr-4 text-right text-sky-700 font-medium">
                    {day.recommendedHours.toFixed(2)} hrs
                  </td>
                  <td className="py-2.5 text-right text-slate-700">
                    {day.energyKwh.toFixed(1)} kWh
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
