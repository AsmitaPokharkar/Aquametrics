import { useMemo, useState } from 'react';
import {
  Droplets,
  LineChart,
  BarChart3,
  Cpu,
  Zap,
  RefreshCw,
  Plus,
  Database,
  Download,
  Trash2,
} from 'lucide-react';
import { NOTEBOOK_METADATA, NOTEBOOK_RECORDS } from './data/notebookData';
import {
  buildPumpingRecommendation,
  calculateEnergySummary,
  exportRecordsToCsv,
  forecastDemandHorizon,
  generateSyntheticDataset,
  type EnergyParams,
} from './lib/waterModel';
import {
  buildManualRecord,
  computeDatasetStats,
  loadCustomDatasets,
  sanitizeFilename,
  saveCustomDatasets,
  triggerCsvDownload,
  upsertRecord,
  type CustomDataset,
} from './lib/datasetManager';
import { OverviewMetrics } from './components/OverviewMetrics';
import { ForecastDashboard } from './components/ForecastDashboard';
import { ExploratoryView } from './components/ExploratoryView';
import { ModelEvaluationView } from './components/ModelEvaluationView';
import { EnergySimulatorView } from './components/EnergySimulatorView';
import { AddDatasetModal } from './components/AddDatasetModal';

type TabId = 'dashboard' | 'eda' | 'evaluation' | 'energy';
type DataMode = 'snapshot' | 'synthetic' | 'custom';

const DEFAULT_ENERGY_PARAMS: EnergyParams = {
  pumpPowerKw: NOTEBOOK_METADATA.energyDefaults.pumpPowerKw,
  pumpRateLph: NOTEBOOK_METADATA.energyDefaults.pumpRateLph,
  fixedHoursPerDay: NOTEBOOK_METADATA.energyDefaults.fixedHoursPerDay,
  co2FactorKgPerKwh: NOTEBOOK_METADATA.energyDefaults.co2FactorKgPerKwh,
  zones: 1,
};

function getNextIsoDate(dateStr: string | null): string {
  if (!dateStr) return '2026-04-01';
  const [y, m, d] = dateStr.split('-').map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d + 1));
  return `${dt.getUTCFullYear()}-${String(dt.getUTCMonth() + 1).padStart(2, '0')}-${String(
    dt.getUTCDate()
  ).padStart(2, '0')}`;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('dashboard');
  const [dataMode, setDataMode] = useState<DataMode>('snapshot');

  // Custom datasets persisted in localStorage
  const [customDatasets, setCustomDatasets] = useState<CustomDataset[]>(() =>
    loadCustomDatasets()
  );
  const [activeCustomId, setActiveCustomId] = useState<string | null>(null);
  const [isAddModalOpen, setIsAddModalOpen] = useState(false);
  const [modalInitialTab, setModalInitialTab] = useState<'upload' | 'paste' | 'manual' | 'manage'>('upload');
  const [storageError, setStorageError] = useState<string | null>(null);
  const [confirmDeleteActive, setConfirmDeleteActive] = useState(false);

  // Quick inline row append for active custom dataset
  const [showAppendForm, setShowAppendForm] = useState(false);
  const [appendDate, setAppendDate] = useState('2026-04-15');
  const [appendDemand, setAppendDemand] = useState('');
  const [appendTemp, setAppendTemp] = useState('27.0');
  const [appendRain, setAppendRain] = useState('');
  const [appendHoliday, setAppendHoliday] = useState(false);
  const [appendError, setAppendError] = useState<string | null>(null);

  // Synthetic dataset generator parameters
  const [synthDays, setSynthDays] = useState(100);
  const [synthBaseDemand, setSynthBaseDemand] = useState(50000);
  const [synthSeed, setSynthSeed] = useState(42);

  // Dashboard interactive controls
  const [horizonDays, setHorizonDays] = useState(5);
  const [tankCapacity, setTankCapacity] = useState(75000);
  const [currentTankPercent, setCurrentTankPercent] = useState(35);
  const [tempOffsetC, setTempOffsetC] = useState(0);

  // Energy simulator parameters
  const [energyParams, setEnergyParams] = useState<EnergyParams>(DEFAULT_ENERGY_PARAMS);

  const activeCustomDataset = useMemo(
    () => customDatasets.find((ds) => ds.id === activeCustomId) ?? null,
    [customDatasets, activeCustomId]
  );

  const activeCustomStats = useMemo(
    () => (activeCustomDataset ? computeDatasetStats(activeCustomDataset.records) : null),
    [activeCustomDataset]
  );

  const records = useMemo(() => {
    if (dataMode === 'custom' && activeCustomDataset) {
      return activeCustomDataset.records;
    }
    if (dataMode === 'synthetic') {
      return generateSyntheticDataset({
        nDays: synthDays,
        baseDemandLiters: synthBaseDemand,
        startDate: '2026-01-01',
        seed: synthSeed,
      });
    }
    return NOTEBOOK_RECORDS;
  }, [dataMode, activeCustomDataset, synthDays, synthBaseDemand, synthSeed]);

  const forecasts = useMemo(
    () =>
      forecastDemandHorizon(
        records,
        horizonDays,
        NOTEBOOK_METADATA.lookbackDays,
        energyParams.pumpRateLph,
        energyParams.pumpPowerKw,
        NOTEBOOK_METADATA.metrics.mae,
        tempOffsetC
      ),
    [records, horizonDays, energyParams.pumpRateLph, energyParams.pumpPowerKw, tempOffsetC]
  );

  const energySummary = useMemo(
    () => calculateEnergySummary(records, energyParams),
    [records, energyParams]
  );

  const recommendation = useMemo(
    () =>
      buildPumpingRecommendation(
        forecasts,
        tankCapacity,
        currentTankPercent,
        energyParams.pumpRateLph,
        energyParams.fixedHoursPerDay
      ),
    [forecasts, tankCapacity, currentTankPercent, energyParams.pumpRateLph, energyParams.fixedHoursPerDay]
  );

  const handleSaveCustomDataset = (dataset: CustomDataset): boolean => {
    const next = [dataset, ...customDatasets];
    const result = saveCustomDatasets(next);
    if (!result.ok) {
      setStorageError(result.error);
      return false;
    }
    setStorageError(null);
    setCustomDatasets(next);
    setActiveCustomId(dataset.id);
    setDataMode('custom');
    setConfirmDeleteActive(false);
    setShowAppendForm(false);
    const stats = computeDatasetStats(dataset.records);
    setAppendDate(getNextIsoDate(stats.endDate));
    return true;
  };

  const handleSelectCustomDataset = (datasetId: string) => {
    const target = customDatasets.find((ds) => ds.id === datasetId);
    if (!target) return;
    setActiveCustomId(target.id);
    setDataMode('custom');
    setConfirmDeleteActive(false);
    setShowAppendForm(false);
    setAppendError(null);
    const stats = computeDatasetStats(target.records);
    setAppendDate(getNextIsoDate(stats.endDate));
  };

  const handleDeleteCustomDataset = (datasetId: string) => {
    const next = customDatasets.filter((ds) => ds.id !== datasetId);
    const result = saveCustomDatasets(next);
    if (!result.ok) {
      setStorageError(result.error);
      return;
    }
    setStorageError(null);
    setCustomDatasets(next);
    if (activeCustomId === datasetId) {
      if (next.length > 0) {
        setActiveCustomId(next[0].id);
      } else {
        setActiveCustomId(null);
        setDataMode('snapshot');
      }
      setConfirmDeleteActive(false);
      setShowAppendForm(false);
    }
  };

  const handleAppendRow = () => {
    if (!activeCustomDataset) return;
    const { record, error } = buildManualRecord({
      date: appendDate,
      demandLiters: appendDemand,
      temperature: appendTemp,
      rainfallMm: appendRain,
      isHoliday: appendHoliday,
    });
    if (error || !record) {
      setAppendError(error ?? 'Invalid reading.');
      return;
    }
    const updatedRecords = upsertRecord(activeCustomDataset.records, record);
    const updatedDataset: CustomDataset = {
      ...activeCustomDataset,
      updatedAt: new Date().toISOString(),
      records: updatedRecords,
    };
    const next = customDatasets.map((ds) =>
      ds.id === activeCustomDataset.id ? updatedDataset : ds
    );
    const result = saveCustomDatasets(next);
    if (!result.ok) {
      setStorageError(result.error);
      setAppendError(result.error);
      return;
    }
    setStorageError(null);
    setAppendError(null);
    setCustomDatasets(next);
    setAppendDemand('');
    setAppendRain('');
    setAppendHoliday(false);
    const stats = computeDatasetStats(updatedRecords);
    setAppendDate(getNextIsoDate(stats.endDate));
  };

  const openAddModal = (tab: 'upload' | 'paste' | 'manual' | 'manage' = 'upload') => {
    setModalInitialTab(tab);
    setStorageError(null);
    setIsAddModalOpen(true);
  };

  const forecastSubtitle =
    dataMode === 'custom' && activeCustomDataset && activeCustomStats
      ? `Custom dataset: ${activeCustomDataset.name} (${activeCustomDataset.zoneLabel}, ${activeCustomStats.startDate} – ${activeCustomStats.endDate}, ${activeCustomStats.count} days).`
      : dataMode === 'synthetic'
      ? `Synthetic dataset generated in-browser (${synthDays} days, seed ${synthSeed}) using notebook factors.`
      : undefined;

  const exploratoryName =
    dataMode === 'custom' && activeCustomDataset
      ? activeCustomDataset.name
      : dataMode === 'synthetic'
      ? `Synthetic Campus (${synthDays}d)`
      : undefined;

  const exploratoryDescription =
    dataMode === 'custom' && activeCustomDataset && activeCustomStats
      ? `Uploaded ${activeCustomDataset.sourceType.toUpperCase()} dataset for ${activeCustomDataset.zoneLabel} (${activeCustomStats.count} days, ${activeCustomStats.missingRainfallCount} blank rainfall rows preserved as —).`
      : dataMode === 'synthetic'
      ? 'Generated in-browser using the notebook seasonal, weekday, holiday, and temperature multipliers.'
      : undefined;

  const tabs: { id: TabId; label: string; icon: typeof LineChart }[] = [
    { id: 'dashboard', label: 'Forecast Dashboard', icon: LineChart },
    { id: 'eda', label: 'Exploratory Analysis', icon: BarChart3 },
    { id: 'evaluation', label: 'Model Evaluation', icon: Cpu },
    { id: 'energy', label: 'Energy & CO₂', icon: Zap },
  ];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Header */}
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto max-w-7xl px-4 py-4 sm:px-6 lg:px-8">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-sky-600 text-white shadow-sm">
                <Droplets className="h-5 w-5" />
              </div>
              <div>
                <h1 className="text-lg font-semibold leading-tight text-slate-900">
                  AquaMetrics - AI-Based Water Demand Forecasting
                </h1>
                <p className="text-xs text-slate-500">
                  {dataMode === 'custom' && activeCustomDataset
                    ? `Custom Dataset · ${activeCustomDataset.name} · ${activeCustomDataset.zoneLabel}`
                    : dataMode === 'synthetic'
                    ? `Synthetic Generator · ${synthDays} Days · Water Operations Dashboard`
                    : 'Water Operations · Demand Forecasting & Pumping Analytics'}
                </p>
              </div>
            </div>

            {/* Dataset Switcher + Add Dataset */}
            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => {
                    setDataMode('snapshot');
                    setConfirmDeleteActive(false);
                    setShowAppendForm(false);
                  }}
                  className={`rounded-md px-3 py-1.5 font-medium transition-colors ${
                    dataMode === 'snapshot'
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Notebook Snapshot (100d)
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setDataMode('synthetic');
                    setConfirmDeleteActive(false);
                    setShowAppendForm(false);
                  }}
                  className={`rounded-md px-3 py-1.5 font-medium transition-colors ${
                    dataMode === 'synthetic'
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Synthetic Generator
                </button>
                {customDatasets.length > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      const targetId = activeCustomId ?? customDatasets[0].id;
                      handleSelectCustomDataset(targetId);
                    }}
                    className={`rounded-md px-3 py-1.5 font-medium transition-colors ${
                      dataMode === 'custom'
                        ? 'bg-white text-slate-900 shadow-sm'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Custom ({customDatasets.length})
                  </button>
                )}
              </div>

              <button
                type="button"
                onClick={() => openAddModal('upload')}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-medium text-white shadow-sm transition-colors hover:bg-sky-700"
              >
                <Plus className="h-3.5 w-3.5" />
                Add Dataset
              </button>
            </div>
          </div>

          {/* Optional Synthetic Data Controls */}
          {dataMode === 'synthetic' && (
            <div className="mt-4 flex flex-wrap items-end gap-4 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
              <div>
                <label className="block font-medium text-slate-600">Days ({synthDays})</label>
                <input
                  type="range"
                  min={30}
                  max={365}
                  step={10}
                  value={synthDays}
                  onChange={(e) => setSynthDays(Number(e.target.value))}
                  className="mt-1 h-2 w-32 accent-sky-600"
                />
              </div>
              <div>
                <label className="block font-medium text-slate-600">
                  Base Demand ({synthBaseDemand.toLocaleString()} L)
                </label>
                <input
                  type="range"
                  min={20000}
                  max={100000}
                  step={5000}
                  value={synthBaseDemand}
                  onChange={(e) => setSynthBaseDemand(Number(e.target.value))}
                  className="mt-1 h-2 w-36 accent-sky-600"
                />
              </div>
              <div>
                <label className="block font-medium text-slate-600">Random Seed</label>
                <div className="mt-1 flex items-center gap-1.5">
                  <input
                    type="number"
                    value={synthSeed}
                    onChange={(e) => setSynthSeed(Number(e.target.value) || 0)}
                    className="w-20 rounded border border-slate-300 bg-white px-2 py-1 text-xs"
                  />
                  <button
                    type="button"
                    onClick={() => setSynthSeed((s) => s + 1)}
                    className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2 py-1 font-medium text-slate-700 hover:bg-slate-100"
                    title="Regenerate with next seed"
                  >
                    <RefreshCw className="h-3 w-3" />
                    Shuffle
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Active Custom Dataset Controls */}
          {dataMode === 'custom' && activeCustomDataset && activeCustomStats && (
            <div className="mt-4 space-y-3 rounded-lg border border-sky-200 bg-sky-50/50 p-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-3">
                  <div className="flex items-center gap-1.5 text-slate-700">
                    <Database className="h-3.5 w-3.5 text-sky-600" />
                    <label htmlFor="custom-dataset-select" className="font-medium sr-only">
                      Active custom dataset
                    </label>
                    <select
                      id="custom-dataset-select"
                      value={activeCustomDataset.id}
                      onChange={(e) => handleSelectCustomDataset(e.target.value)}
                      className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-900 focus:border-sky-500 focus:outline-none"
                    >
                      {customDatasets.map((ds) => (
                        <option key={ds.id} value={ds.id}>
                          {ds.name} ({ds.records.length}d)
                        </option>
                      ))}
                    </select>
                  </div>
                  <span className="text-[11px] text-slate-600 tabular-nums">
                    {activeCustomDataset.zoneLabel} · {activeCustomDataset.sourceType.toUpperCase()} ·{' '}
                    {activeCustomStats.startDate} → {activeCustomStats.endDate} · Avg{' '}
                    {activeCustomStats.avgDemand.toLocaleString()} L/d
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      setShowAppendForm((prev) => !prev);
                      setAppendError(null);
                      setAppendDate(getNextIsoDate(activeCustomStats.endDate));
                    }}
                    className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100"
                  >
                    <Plus className="h-3 w-3" />
                    {showAppendForm ? 'Hide Row Form' : 'Add Row'}
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      triggerCsvDownload(
                        exportRecordsToCsv(activeCustomDataset.records),
                        `${sanitizeFilename(activeCustomDataset.name)}.csv`
                      )
                    }
                    className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100"
                  >
                    <Download className="h-3 w-3" />
                    Export
                  </button>
                  <button
                    type="button"
                    onClick={() => openAddModal('manage')}
                    className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100"
                  >
                    Manage
                  </button>
                  {confirmDeleteActive ? (
                    <>
                      <button
                        type="button"
                        onClick={() => handleDeleteCustomDataset(activeCustomDataset.id)}
                        className="rounded-md bg-red-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-red-700"
                      >
                        Confirm Delete
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteActive(false)}
                        className="rounded-md border border-slate-300 bg-white px-2 py-1 text-[11px] font-medium text-slate-600 hover:bg-slate-100"
                      >
                        Cancel
                      </button>
                    </>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setConfirmDeleteActive(true)}
                      className="inline-flex items-center rounded-md border border-slate-300 bg-white p-1.5 text-slate-500 hover:border-red-200 hover:bg-red-50 hover:text-red-600"
                      title="Delete active custom dataset"
                      aria-label="Delete active custom dataset"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>
              </div>

              {showAppendForm && (
                <div className="border-t border-sky-200/80 pt-3">
                  <div className="flex flex-wrap items-end gap-2.5">
                    <div>
                      <label htmlFor="append-date" className="block text-[11px] text-slate-600">
                        Date
                      </label>
                      <input
                        id="append-date"
                        type="date"
                        value={appendDate}
                        onChange={(e) => setAppendDate(e.target.value)}
                        className="mt-1 rounded-md border border-slate-300 bg-white px-2 py-1 text-xs"
                      />
                    </div>
                    <div>
                      <label htmlFor="append-demand" className="block text-[11px] text-slate-600">
                        Demand (L)
                      </label>
                      <input
                        id="append-demand"
                        type="number"
                        min={0}
                        step={100}
                        placeholder="50000"
                        value={appendDemand}
                        onChange={(e) => setAppendDemand(e.target.value)}
                        className="mt-1 w-28 rounded-md border border-slate-300 bg-white px-2 py-1 text-xs tabular-nums"
                      />
                    </div>
                    <div>
                      <label htmlFor="append-temp" className="block text-[11px] text-slate-600">
                        Temp (°C)
                      </label>
                      <input
                        id="append-temp"
                        type="number"
                        step={0.1}
                        value={appendTemp}
                        onChange={(e) => setAppendTemp(e.target.value)}
                        className="mt-1 w-20 rounded-md border border-slate-300 bg-white px-2 py-1 text-xs tabular-nums"
                      />
                    </div>
                    <div>
                      <label htmlFor="append-rain" className="block text-[11px] text-slate-600">
                        Rain (mm)
                      </label>
                      <input
                        id="append-rain"
                        type="number"
                        min={0}
                        step={0.1}
                        placeholder="blank = —"
                        value={appendRain}
                        onChange={(e) => setAppendRain(e.target.value)}
                        className="mt-1 w-24 rounded-md border border-slate-300 bg-white px-2 py-1 text-xs tabular-nums"
                      />
                    </div>
                    <label className="flex items-center gap-1.5 pb-1 text-[11px] text-slate-700 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={appendHoliday}
                        onChange={(e) => setAppendHoliday(e.target.checked)}
                        className="rounded border-slate-300 accent-sky-600"
                      />
                      Holiday
                    </label>
                    <button
                      type="button"
                      onClick={handleAppendRow}
                      className="inline-flex items-center gap-1 rounded-md bg-sky-600 px-3 py-1 text-xs font-medium text-white hover:bg-sky-700"
                    >
                      <Plus className="h-3.5 w-3.5" />
                      Append Reading
                    </button>
                  </div>
                  {appendError && (
                    <p className="mt-1.5 text-[11px] text-red-600">{appendError}</p>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Tab Navigation */}
          <nav className="mt-4 flex gap-1 overflow-x-auto border-b border-transparent -mb-px">
            {tabs.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`inline-flex shrink-0 items-center gap-1.5 border-b-2 px-3 py-2.5 text-xs font-medium transition-colors ${
                    isActive
                      ? 'border-sky-600 text-sky-700'
                      : 'border-transparent text-slate-500 hover:border-slate-300 hover:text-slate-700'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {tab.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6 lg:px-8">
        <OverviewMetrics
          energySummary={energySummary}
          singleZoneAvgDemand={
            records.length > 0
              ? records.reduce((sum, r) => sum + r.demandLiters, 0) / records.length
              : 0
          }
          nextDayForecastLiters={forecasts[0]?.predictedLiters ?? 0}
        />

        {activeTab === 'dashboard' && (
          <ForecastDashboard
            records={records}
            forecasts={forecasts}
            recommendation={recommendation}
            horizonDays={horizonDays}
            onHorizonChange={setHorizonDays}
            tankCapacity={tankCapacity}
            onTankCapacityChange={setTankCapacity}
            currentTankPercent={currentTankPercent}
            onTankPercentChange={setCurrentTankPercent}
            tempOffsetC={tempOffsetC}
            onTempOffsetChange={setTempOffsetC}
            isNotebookSnapshot={dataMode === 'snapshot'}
            datasetSubtitle={forecastSubtitle}
          />
        )}

        {activeTab === 'eda' && (
          <ExploratoryView
            records={records}
            datasetName={exploratoryName}
            datasetDescription={exploratoryDescription}
          />
        )}

        {activeTab === 'evaluation' && <ModelEvaluationView />}

        {activeTab === 'energy' && (
          <EnergySimulatorView
            params={energyParams}
            summary={energySummary}
            onChange={setEnergyParams}
            onReset={() => setEnergyParams(DEFAULT_ENERGY_PARAMS)}
          />
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white py-4 text-center text-xs text-slate-500">
        AquaMetrics · Universal Water Operations, Demand Forecasting &amp; Pumping Analytics Dashboard
      </footer>

      <AddDatasetModal
        isOpen={isAddModalOpen}
        initialTab={modalInitialTab}
        existingDatasets={customDatasets}
        activeDatasetId={activeCustomId}
        storageError={storageError}
        onClose={() => setIsAddModalOpen(false)}
        onSaveDataset={handleSaveCustomDataset}
        onSelectDataset={handleSelectCustomDataset}
        onDeleteDataset={handleDeleteCustomDataset}
      />
    </div>
  );
}
