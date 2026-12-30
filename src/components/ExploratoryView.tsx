import { useState, useMemo } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ZAxis,
} from 'recharts';
import { Download } from 'lucide-react';
import type { DailyRecord } from '../data/notebookData';
import { exportRecordsToCsv, formatShortDate, getDayName } from '../lib/waterModel';

import { sanitizeFilename, triggerCsvDownload } from '../lib/datasetManager';

interface ExploratoryViewProps {
  records: DailyRecord[];
  datasetName?: string;
  datasetDescription?: string;
}

export function ExploratoryView({
  records,
  datasetName,
  datasetDescription,
}: ExploratoryViewProps) {
  const [filterType, setFilterType] = useState<'all' | 'weekday' | 'weekend' | 'holiday'>('all');
  const [showAllRows, setShowAllRows] = useState(false);

  const lineData = useMemo(
    () =>
      records.map((r) => ({
        date: r.date,
        label: formatShortDate(r.date),
        demandLiters: r.demandLiters,
        temperature: r.temperature,
      })),
    [records]
  );

  const scatterData = useMemo(
    () =>
      records.map((r) => ({
        date: r.date,
        temperature: r.temperature,
        demandLiters: r.demandLiters,
        type: r.isHoliday ? 'Holiday' : r.dayOfWeek >= 5 ? 'Weekend' : 'Weekday',
      })),
    [records]
  );

  const filteredRecords = useMemo(() => {
    return records.filter((r) => {
      if (filterType === 'holiday') return r.isHoliday === 1;
      if (filterType === 'weekend') return r.dayOfWeek >= 5 && r.isHoliday === 0;
      if (filterType === 'weekday') return r.dayOfWeek < 5 && r.isHoliday === 0;
      return true;
    });
  }, [records, filterType]);

  const displayedRows = showAllRows ? filteredRecords : filteredRecords.slice(0, 15);

  const handleDownloadCsv = () => {
    const csv = exportRecordsToCsv(records);
    const filename = datasetName
      ? `${sanitizeFilename(datasetName)}.csv`
      : 'water_demand_dataset.csv';
    triggerCsvDownload(csv, filename);
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Daily Demand vs Time */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="text-sm font-semibold text-slate-900">
            Daily Water Demand - {datasetName ?? 'Baseline Snapshot'}
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            {datasetDescription ??
              'Sharp drops on Jan 1 (New Year) and Jan 26 (Republic Day) reflect the 0.6× holiday factor.'}
          </p>
          <div className="mt-4 h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={lineData} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="label"
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  minTickGap={28}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  tickFormatter={(v) => `${Math.round(v / 1000)}k`}
                />
                <Tooltip
                  formatter={(v: number) => [`${v.toLocaleString()} L`, 'Demand']}
                  labelFormatter={(_, payload) => payload?.[0]?.payload?.date ?? ''}
                  contentStyle={{ borderRadius: 8, borderColor: '#cbd5e1', fontSize: 12 }}
                />
                <Line
                  type="monotone"
                  dataKey="demandLiters"
                  stroke="#0284c7"
                  strokeWidth={2}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Demand vs Temperature Scatter */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="text-sm font-semibold text-slate-900">Demand vs Temperature</h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Higher temperatures (&gt;25°C) lift consumption by +1% per degree above threshold.
          </p>
          <div className="mt-4 h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  type="number"
                  dataKey="temperature"
                  name="Temperature"
                  unit="°C"
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  domain={['auto', 'auto']}
                />
                <YAxis
                  type="number"
                  dataKey="demandLiters"
                  name="Demand"
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  tickFormatter={(v) => `${Math.round(v / 1000)}k`}
                />
                <ZAxis range={[40, 40]} />
                <Tooltip
                  cursor={{ strokeDasharray: '3 3' }}
                  content={({ payload }) => {
                    if (!payload || !payload.length) return null;
                    const p = payload[0].payload as (typeof scatterData)[number];
                    return (
                      <div className="rounded-lg border border-slate-200 bg-white p-2.5 text-xs shadow-md">
                        <p className="font-semibold text-slate-900">{p.date} ({p.type})</p>
                        <p className="mt-0.5 text-slate-600">Temp: {p.temperature.toFixed(1)}°C</p>
                        <p className="text-sky-700 font-medium">
                          Demand: {p.demandLiters.toLocaleString()} L
                        </p>
                      </div>
                    );
                  }}
                />
                <Scatter
                  name="Weekday"
                  data={scatterData.filter((d) => d.type === 'Weekday')}
                  fill="#0284c7"
                />
                <Scatter
                  name="Weekend"
                  data={scatterData.filter((d) => d.type === 'Weekend')}
                  fill="#f59e0b"
                />
                <Scatter
                  name="Holiday"
                  data={scatterData.filter((d) => d.type === 'Holiday')}
                  fill="#ef4444"
                />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-1 flex items-center justify-center gap-4 text-[11px] text-slate-600">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-sky-600" /> Weekday
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-amber-500" /> Weekend
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-red-500" /> Holiday
            </span>
          </div>
        </div>
      </div>

      {/* Dataset Table */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Dataset Explorer ({filteredRecords.length} rows)
            </h3>
            <p className="mt-0.5 text-xs text-slate-500">
              Features used for MinMax scaling and LSTM sequence windows.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={filterType}
              onChange={(e) => setFilterType(e.target.value as typeof filterType)}
              className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 focus:border-sky-500 focus:outline-none"
            >
              <option value="all">All Days</option>
              <option value="weekday">Weekdays</option>
              <option value="weekend">Weekends</option>
              <option value="holiday">Holidays</option>
            </select>
            <button
              type="button"
              onClick={handleDownloadCsv}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
            >
              <Download className="h-3.5 w-3.5" />
              Export CSV
            </button>
          </div>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[640px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-4 font-medium">Date</th>
                <th className="py-2 pr-4 font-medium">Day</th>
                <th className="py-2 pr-4 font-medium text-right">Demand (L)</th>
                <th className="py-2 pr-4 font-medium text-right">Temp (°C)</th>
                <th className="py-2 pr-4 font-medium text-right">Rainfall (mm)</th>
                <th className="py-2 font-medium text-center">Holiday</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {displayedRows.map((r) => (
                <tr key={r.date} className="hover:bg-slate-50">
                  <td className="py-2 pr-4 font-medium text-slate-900">{r.date}</td>
                  <td className="py-2 pr-4 text-slate-600">{getDayName(r.dayOfWeek)}</td>
                  <td className="py-2 pr-4 text-right font-medium text-slate-900">
                    {r.demandLiters.toLocaleString()}
                  </td>
                  <td className="py-2 pr-4 text-right text-slate-700">{r.temperature.toFixed(1)}</td>
                  <td className="py-2 pr-4 text-right text-slate-500">
                    {r.rainfallMm === null ? '—' : r.rainfallMm.toFixed(1)}
                  </td>
                  <td className="py-2 text-center text-slate-700">
                    {r.isHoliday === 1 ? 'Yes' : 'No'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {filteredRecords.length > 15 && (
          <div className="mt-3 text-center">
            <button
              type="button"
              onClick={() => setShowAllRows((prev) => !prev)}
              className="text-xs font-medium text-sky-700 hover:underline"
            >
              {showAllRows
                ? 'Show first 15 rows'
                : `Show all ${filteredRecords.length} rows`}
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
