import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
} from 'recharts';
import { Layers, Info } from 'lucide-react';
import {
  NOTEBOOK_METADATA,
  NOTEBOOK_TEST_PREDICTIONS,
  NOTEBOOK_TRAINING_HISTORY,
} from '../data/notebookData';
import { buildErrorHistogram, formatShortDate } from '../lib/waterModel';

export function ModelEvaluationView() {
  const testChartData = NOTEBOOK_TEST_PREDICTIONS.map((item) => ({
    ...item,
    label: formatShortDate(item.date),
  }));

  const errorHistogram = buildErrorHistogram(
    NOTEBOOK_TEST_PREDICTIONS.map((t) => t.error),
    7
  );

  return (
    <div className="space-y-6">
      {/* Metrics Summary */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">MAE (Test Set)</p>
          <p className="mt-2 text-2xl font-semibold text-slate-900">
            {NOTEBOOK_METADATA.metrics.mae.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })} L
          </p>
          <p className="mt-1 text-xs text-slate-500">Mean absolute error over 13 test days</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">RMSE (Test Set)</p>
          <p className="mt-2 text-2xl font-semibold text-slate-900">
            {NOTEBOOK_METADATA.metrics.rmse.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })} L
          </p>
          <p className="mt-1 text-xs text-slate-500">Root mean squared error</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">R² Score (Test Set)</p>
          <p className="mt-2 text-2xl font-semibold text-slate-900">
            {NOTEBOOK_METADATA.metrics.r2.toFixed(3)}
          </p>
          <p className="mt-1 text-xs text-slate-500">Small 100-day synthetic sample</p>
        </div>
      </div>

      <div className="rounded-lg border border-sky-200 bg-sky-50 px-4 py-3 text-xs text-sky-900">
        <div className="flex items-start gap-2.5">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-sky-600" />
          <p className="leading-relaxed">
            These results come directly from the executed TensorFlow/Keras LSTM run in{' '}
            <span className="font-medium">{NOTEBOOK_METADATA.sourceFile}</span>. As noted in the
            repository&apos;s <span className="font-medium">Info</span> file, the negative R² reflects
            having only 100 synthetic samples (73 train / 13 test sequences with lookback=7); retraining
            on larger real campus meter data is planned to improve variance explained.
          </p>
        </div>
      </div>

      {/* Actual vs Predicted */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="text-sm font-semibold text-slate-900">
          Actual vs Predicted Demand (Test Set: Mar 29 – Apr 10, 2026)
        </h2>
        <div className="mt-4 h-[300px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={testChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="label" tick={{ fontSize: 11, fill: '#64748b' }} />
              <YAxis
                tick={{ fontSize: 11, fill: '#64748b' }}
                tickFormatter={(v) => `${Math.round(v / 1000)}k`}
                domain={['auto', 'auto']}
              />
              <Tooltip
                formatter={(v: number, name: string) => [`${Math.round(v).toLocaleString()} L`, name]}
                contentStyle={{ borderRadius: 8, borderColor: '#cbd5e1', fontSize: 12 }}
              />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Line
                type="monotone"
                dataKey="actual"
                name="Actual"
                stroke="#2563eb"
                strokeWidth={2.2}
                dot={{ r: 3 }}
              />
              <Line
                type="monotone"
                dataKey="predicted"
                name="Predicted (LSTM)"
                stroke="#ea580c"
                strokeWidth={2.2}
                strokeDasharray="5 4"
                dot={{ r: 3 }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Training & Validation Loss */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">
            Training &amp; Validation Loss (MSE)
          </h3>
          <p className="mt-0.5 text-xs text-slate-500">
            Early stopping (patience=10) halted at epoch 16; best weights restored from epoch 6 (val_loss 0.0167).
          </p>
          <div className="mt-4 h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={NOTEBOOK_TRAINING_HISTORY} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: '#64748b' }} />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} />
                <Tooltip
                  formatter={(v: number, name: string) => [v.toFixed(4), name]}
                  contentStyle={{ borderRadius: 8, borderColor: '#cbd5e1', fontSize: 12 }}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <ReferenceLine
                  x={NOTEBOOK_METADATA.bestEpoch}
                  stroke="#10b981"
                  strokeDasharray="4 4"
                  label={{ value: 'Best (Ep 6)', position: 'top', fill: '#047857', fontSize: 10 }}
                />
                <Line
                  type="monotone"
                  dataKey="loss"
                  name="Training Loss"
                  stroke="#0284c7"
                  strokeWidth={2}
                  dot={{ r: 2.5 }}
                />
                <Line
                  type="monotone"
                  dataKey="valLoss"
                  name="Validation Loss"
                  stroke="#f59e0b"
                  strokeWidth={2}
                  dot={{ r: 2.5 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Error Distribution */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">
            Forecast Error Distribution (Actual − Predicted)
          </h3>
          <p className="mt-0.5 text-xs text-slate-500">
            Histogram of test-set residuals in liters across 13 evaluation days.
          </p>
          <div className="mt-4 h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={errorHistogram} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="range" tick={{ fontSize: 11, fill: '#64748b' }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#64748b' }} />
                <Tooltip
                  formatter={(v: number) => [v, 'Days']}
                  contentStyle={{ borderRadius: 8, borderColor: '#cbd5e1', fontSize: 12 }}
                />
                <Bar dataKey="count" name="Frequency" fill="#6366f1" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Model Architecture */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-indigo-600" />
          <h3 className="text-sm font-semibold text-slate-900">
            LSTM Model Architecture &amp; Preprocessing
          </h3>
        </div>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[520px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-4 font-medium">Layer / Stage</th>
                <th className="py-2 pr-4 font-medium">Configuration</th>
                <th className="py-2 font-medium text-right">Parameters</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              <tr>
                <td className="py-2 pr-4 font-medium text-slate-900">Preprocessing</td>
                <td className="py-2 pr-4 text-slate-600">
                  MinMaxScaler [0,1], 80/20 chronological split, lookback = 7, features = 6
                </td>
                <td className="py-2 text-right text-slate-500">—</td>
              </tr>
              <tr>
                <td className="py-2 pr-4 font-medium text-slate-900">LSTM</td>
                <td className="py-2 pr-4 text-slate-600">64 units, activation=tanh, return_sequences=False</td>
                <td className="py-2 text-right text-slate-900">18,176</td>
              </tr>
              <tr>
                <td className="py-2 pr-4 font-medium text-slate-900">Dropout</td>
                <td className="py-2 pr-4 text-slate-600">Rate = 0.2</td>
                <td className="py-2 text-right text-slate-500">0</td>
              </tr>
              <tr>
                <td className="py-2 pr-4 font-medium text-slate-900">Dense</td>
                <td className="py-2 pr-4 text-slate-600">1 output unit (next-day demand)</td>
                <td className="py-2 text-right text-slate-900">65</td>
              </tr>
              <tr className="bg-slate-50 font-medium">
                <td className="py-2 pr-4 text-slate-900">Total</td>
                <td className="py-2 pr-4 text-slate-600">Optimizer: Adam · Loss: MSE · Batch size: 16</td>
                <td className="py-2 text-right text-slate-900">18,241</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
