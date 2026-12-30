import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
} from 'recharts';
import { RotateCcw } from 'lucide-react';
import { NOTEBOOK_METADATA } from '../data/notebookData';
import type { EnergyParams, EnergySummary } from '../lib/waterModel';

interface EnergySimulatorViewProps {
  params: EnergyParams;
  summary: EnergySummary;
  onChange: (next: EnergyParams) => void;
  onReset: () => void;
}

export function EnergySimulatorView({
  params,
  summary,
  onChange,
  onReset,
}: EnergySimulatorViewProps) {
  const chartData = [
    {
      name: 'Baseline (Fixed)',
      kwh: Math.round(summary.baselineEnergyKwh),
      fill: '#94a3b8',
    },
    {
      name: 'Optimized (Demand-Based)',
      kwh: Math.round(summary.optimizedEnergyKwh),
      fill: '#0284c7',
    },
  ];

  const isNotebookDefault =
    params.pumpPowerKw === NOTEBOOK_METADATA.energyDefaults.pumpPowerKw &&
    params.pumpRateLph === NOTEBOOK_METADATA.energyDefaults.pumpRateLph &&
    params.fixedHoursPerDay === NOTEBOOK_METADATA.energyDefaults.fixedHoursPerDay &&
    params.co2FactorKgPerKwh === NOTEBOOK_METADATA.energyDefaults.co2FactorKgPerKwh &&
    params.zones === 1;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Controls */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Pump &amp; Grid Parameters</h2>
            {!isNotebookDefault && (
              <button
                type="button"
                onClick={onReset}
                className="inline-flex items-center gap-1 text-xs font-medium text-sky-700 hover:underline"
              >
                <RotateCcw className="h-3 w-3" />
                Reset
              </button>
            )}
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Baseline pumping defaults (10 kW, 20,000 L/h, 3 h/day, 0.8 kg CO₂/kWh) — adjust for any facility.
          </p>

          <div className="mt-5 space-y-5">
            <div>
              <div className="flex justify-between text-xs">
                <label className="font-medium text-slate-700">Pump Motor Power</label>
                <span className="font-semibold text-slate-900">{params.pumpPowerKw} kW</span>
              </div>
              <input
                type="range"
                min={5}
                max={25}
                step={1}
                value={params.pumpPowerKw}
                onChange={(e) => onChange({ ...params, pumpPowerKw: Number(e.target.value) })}
                className="mt-2 h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-sky-600"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label className="font-medium text-slate-700">Pump Flow Rate</label>
                <span className="font-semibold text-slate-900">
                  {params.pumpRateLph.toLocaleString()} L/h
                </span>
              </div>
              <input
                type="range"
                min={10000}
                max={40000}
                step={1000}
                value={params.pumpRateLph}
                onChange={(e) => onChange({ ...params, pumpRateLph: Number(e.target.value) })}
                className="mt-2 h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-sky-600"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label className="font-medium text-slate-700">Baseline Fixed Pumping</label>
                <span className="font-semibold text-slate-900">
                  {params.fixedHoursPerDay.toFixed(1)} hrs/day
                </span>
              </div>
              <input
                type="range"
                min={1.5}
                max={6}
                step={0.5}
                value={params.fixedHoursPerDay}
                onChange={(e) => onChange({ ...params, fixedHoursPerDay: Number(e.target.value) })}
                className="mt-2 h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-sky-600"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label className="font-medium text-slate-700">Grid Emission Factor</label>
                <span className="font-semibold text-slate-900">
                  {params.co2FactorKgPerKwh.toFixed(2)} kg CO₂/kWh
                </span>
              </div>
              <input
                type="range"
                min={0.3}
                max={1.2}
                step={0.05}
                value={params.co2FactorKgPerKwh}
                onChange={(e) => onChange({ ...params, co2FactorKgPerKwh: Number(e.target.value) })}
                className="mt-2 h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-emerald-600"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label className="font-medium text-slate-700">Zones Scaled</label>
                <span className="font-semibold text-slate-900">
                  {params.zones} {params.zones === 1 ? 'zone' : 'zones'}
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={5}
                step={1}
                value={params.zones}
                onChange={(e) => onChange({ ...params, zones: Number(e.target.value) })}
                className="mt-2 h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-indigo-600"
              />
            </div>
          </div>
        </div>

        {/* Comparison Chart + Breakdown */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-2">
          <h2 className="text-sm font-semibold text-slate-900">
            Energy Consumption Comparison ({summary.days} days, {params.zones}{' '}
            {params.zones === 1 ? 'zone' : 'zones'})
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Total water demand: {Math.round(summary.totalDemandLiters).toLocaleString()} L · Optimized run time:{' '}
            {summary.optimizedHours.toFixed(1)} hrs total
          </p>

          <div className="mt-4 h-[270px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 12, right: 20, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#334155' }} />
                <YAxis
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  tickFormatter={(v) => `${v.toLocaleString()} kWh`}
                />
                <Tooltip
                  formatter={(v: number) => [`${v.toLocaleString()} kWh`, 'Energy']}
                  contentStyle={{ borderRadius: 8, borderColor: '#cbd5e1', fontSize: 12 }}
                />
                <Bar dataKey="kwh" radius={[6, 6, 0, 0]} maxBarSize={96}>
                  {chartData.map((entry) => (
                    <Cell key={entry.name} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-[11px] text-slate-500">Energy Saved</p>
              <p className="mt-1 text-base font-semibold text-slate-900">
                {Math.round(summary.savingsKwh).toLocaleString()} kWh
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-[11px] text-slate-500">Reduction</p>
              <p className="mt-1 text-base font-semibold text-emerald-700">
                {summary.savingsPercent.toFixed(1)}%
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-[11px] text-slate-500">CO₂ Avoided</p>
              <p className="mt-1 text-base font-semibold text-slate-900">
                {Math.round(summary.co2AvoidedKg).toLocaleString()} kg
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-[11px] text-slate-500">Annual (300d) CO₂</p>
              <p className="mt-1 text-base font-semibold text-emerald-700">
                {(summary.annualCo2AvoidedKg / 1000).toFixed(2)} t
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
