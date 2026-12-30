import { Droplets, Zap, Leaf, Target } from 'lucide-react';
import type { EnergySummary } from '../lib/waterModel';
import { NOTEBOOK_METADATA } from '../data/notebookData';

interface OverviewMetricsProps {
  energySummary: EnergySummary;
  singleZoneAvgDemand: number;
  nextDayForecastLiters: number;
}

export function OverviewMetrics({
  energySummary,
  singleZoneAvgDemand,
  nextDayForecastLiters,
}: OverviewMetricsProps) {
  const displayMaePct =
    singleZoneAvgDemand > 0 ? (NOTEBOOK_METADATA.metrics.mae / singleZoneAvgDemand) * 100 : 0;

  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex items-center justify-between">
          <span className="text-xs font-medium uppercase tracking-wider text-slate-500">
            Avg Daily Demand
          </span>
          <Droplets className="h-4 w-4 text-sky-600" />
        </div>
        <p className="mt-2 text-2xl font-semibold text-slate-900">
          {Math.round(energySummary.avgDailyDemandLiters).toLocaleString()} L
        </p>
        <p className="mt-1 text-xs text-slate-500">
          Next-day forecast: <span className="font-medium text-slate-700">{nextDayForecastLiters.toLocaleString()} L</span>
        </p>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex items-center justify-between">
          <span className="text-xs font-medium uppercase tracking-wider text-slate-500">
            LSTM Test MAE
          </span>
          <Target className="h-4 w-4 text-indigo-600" />
        </div>
        <p className="mt-2 text-2xl font-semibold text-slate-900">
          {NOTEBOOK_METADATA.metrics.mae.toLocaleString(undefined, { maximumFractionDigits: 0 })} L
        </p>
        <p className="mt-1 text-xs text-emerald-700">
          {displayMaePct.toFixed(1)}% of avg demand (target &lt;10%)
        </p>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex items-center justify-between">
          <span className="text-xs font-medium uppercase tracking-wider text-slate-500">
            Energy Saved ({energySummary.days}d)
          </span>
          <Zap className="h-4 w-4 text-amber-500" />
        </div>
        <p className="mt-2 text-2xl font-semibold text-slate-900">
          {Math.round(energySummary.savingsKwh).toLocaleString()} kWh
        </p>
        <p className="mt-1 text-xs text-slate-500">
          <span className={energySummary.savingsPercent >= 0 ? 'font-medium text-emerald-700' : 'font-medium text-rose-600'}>
            {energySummary.savingsPercent.toFixed(1)}%
          </span>{' '}
          vs fixed schedule ({Math.round(energySummary.baselineEnergyKwh).toLocaleString()} kWh)
        </p>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex items-center justify-between">
          <span className="text-xs font-medium uppercase tracking-wider text-slate-500">
            CO₂ Avoided ({energySummary.days}d)
          </span>
          <Leaf className="h-4 w-4 text-emerald-600" />
        </div>
        <p className="mt-2 text-2xl font-semibold text-slate-900">
          {Math.round(energySummary.co2AvoidedKg).toLocaleString()} kg
        </p>
        <p className="mt-1 text-xs text-slate-500">
          ~{Math.round(energySummary.annualCo2AvoidedKg).toLocaleString()} kg / 300-day year
        </p>
      </div>
    </div>
  );
}
