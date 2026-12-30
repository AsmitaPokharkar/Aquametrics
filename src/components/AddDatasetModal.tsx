import { useEffect, useMemo, useRef, useState } from 'react';
import {
  X,
  Upload,
  FileSpreadsheet,
  Plus,
  Trash2,
  Download,
  AlertTriangle,
  CheckCircle2,
  Database,
  FileText,
  Table2,
} from 'lucide-react';
import type { DailyRecord } from '../data/notebookData';
import {
  SAMPLE_DATASET_CSV,
  buildManualRecord,
  computeDatasetStats,
  createDatasetId,
  parseDatasetInput,
  sanitizeFilename,
  triggerCsvDownload,
  upsertRecord,
  type ColumnMapping,
  type CustomDataset,
  type CustomDatasetSource,
} from '../lib/datasetManager';
import { exportRecordsToCsv, getDayName } from '../lib/waterModel';

type ModalTab = 'upload' | 'paste' | 'manual' | 'manage';

interface AddDatasetModalProps {
  isOpen: boolean;
  initialTab?: ModalTab;
  existingDatasets: CustomDataset[];
  activeDatasetId: string | null;
  storageError: string | null;
  onClose: () => void;
  onSaveDataset: (dataset: CustomDataset) => boolean;
  onSelectDataset: (datasetId: string) => void;
  onDeleteDataset: (datasetId: string) => void;
}

function nextDefaultDate(rows: DailyRecord[]): string {
  if (rows.length === 0) return '2026-04-01';
  const last = rows[rows.length - 1].date;
  const [y, m, d] = last.split('-').map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d + 1));
  return `${dt.getUTCFullYear()}-${String(dt.getUTCMonth() + 1).padStart(2, '0')}-${String(
    dt.getUTCDate()
  ).padStart(2, '0')}`;
}

export function AddDatasetModal({
  isOpen,
  initialTab = 'upload',
  existingDatasets,
  activeDatasetId,
  storageError,
  onClose,
  onSaveDataset,
  onSelectDataset,
  onDeleteDataset,
}: AddDatasetModalProps) {
  const [activeTab, setActiveTab] = useState<ModalTab>(initialTab);
  const [datasetName, setDatasetName] = useState('');
  const [zoneLabel, setZoneLabel] = useState('Primary Zone');

  // Upload state
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [uploadedFileName, setUploadedFileName] = useState('');
  const [uploadedText, setUploadedText] = useState('');
  const [uploadReadError, setUploadReadError] = useState<string | null>(null);
  const [uploadMapping, setUploadMapping] = useState<Partial<ColumnMapping> | undefined>(undefined);

  // Paste state
  const [pasteText, setPasteText] = useState('');
  const [pasteFormat, setPasteFormat] = useState<'auto' | 'csv' | 'json'>('auto');
  const [pasteMapping, setPasteMapping] = useState<Partial<ColumnMapping> | undefined>(undefined);
  const [showColumnMapper, setShowColumnMapper] = useState(false);

  // Manual entry state
  const [manualRows, setManualRows] = useState<DailyRecord[]>([]);
  const [manualDate, setManualDate] = useState('2026-04-01');
  const [manualDemand, setManualDemand] = useState('');
  const [manualTemp, setManualTemp] = useState('27.0');
  const [manualRain, setManualRain] = useState('');
  const [manualHoliday, setManualHoliday] = useState(false);
  const [manualError, setManualError] = useState<string | null>(null);

  // Delete confirmation inside Manage tab
  const [pendingDeleteId, setPendingDeleteId] = useState<string | null>(null);

  useEffect(() => {
    if (isOpen) {
      setActiveTab(initialTab);
      setPendingDeleteId(null);
    }
  }, [isOpen, initialTab]);

  useEffect(() => {
    if (!isOpen) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  const uploadResult = useMemo(
    () => (uploadedText ? parseDatasetInput(uploadedText, 'auto', uploadMapping) : null),
    [uploadedText, uploadMapping]
  );

  const pasteResult = useMemo(
    () => (pasteText.trim() ? parseDatasetInput(pasteText, pasteFormat, pasteMapping) : null),
    [pasteText, pasteFormat, pasteMapping]
  );

  const manualStats = useMemo(() => computeDatasetStats(manualRows), [manualRows]);

  if (!isOpen) return null;

  const resetInputs = () => {
    setDatasetName('');
    setZoneLabel('Primary Zone');
    setUploadedFileName('');
    setUploadedText('');
    setUploadReadError(null);
    setUploadMapping(undefined);
    setPasteText('');
    setPasteMapping(undefined);
    setShowColumnMapper(false);
    setManualRows([]);
    setManualDate('2026-04-01');
    setManualDemand('');
    setManualTemp('27.0');
    setManualRain('');
    setManualHoliday(false);
    setManualError(null);
  };

  const loadFile = (file: File) => {
    setUploadReadError(null);
    const lower = file.name.toLowerCase();
    if (!lower.endsWith('.csv') && !lower.endsWith('.json') && !lower.endsWith('.txt')) {
      setUploadReadError('Please choose a .csv or .json file.');
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const content = typeof reader.result === 'string' ? reader.result : '';
      setUploadedFileName(file.name);
      setUploadedText(content);
      setUploadMapping(undefined);
      setShowColumnMapper(false);
      if (!datasetName.trim()) {
        const cleanName = file.name
          .replace(/\.(csv|json|txt)$/i, '')
          .replace(/[_-]+/g, ' ')
          .trim();
        if (cleanName) setDatasetName(cleanName);
      }
    };
    reader.onerror = () => {
      setUploadReadError('Could not read the selected file. Please try again.');
    };
    reader.readAsText(file);
  };

  const handleAddManualRow = () => {
    const { record, error } = buildManualRecord({
      date: manualDate,
      demandLiters: manualDemand,
      temperature: manualTemp,
      rainfallMm: manualRain,
      isHoliday: manualHoliday,
    });
    if (error || !record) {
      setManualError(error ?? 'Invalid entry.');
      return;
    }
    setManualError(null);
    const updated = upsertRecord(manualRows, record);
    setManualRows(updated);
    setManualDate(nextDefaultDate(updated));
    setManualDemand('');
    setManualRain('');
    setManualHoliday(false);
  };

  const handleRemoveManualRow = (date: string) => {
    setManualRows((prev) => prev.filter((r) => r.date !== date));
  };

  const activeRecords: DailyRecord[] =
    activeTab === 'upload'
      ? uploadResult?.records ?? []
      : activeTab === 'paste'
      ? pasteResult?.records ?? []
      : activeTab === 'manual'
      ? manualRows
      : [];

  const activeSource: CustomDatasetSource =
    activeTab === 'upload'
      ? uploadResult?.detectedFormat ?? 'csv'
      : activeTab === 'paste'
      ? pasteResult?.detectedFormat ?? 'csv'
      : 'manual';

  const activeErrors: string[] =
    activeTab === 'upload'
      ? uploadResult?.errors ?? []
      : activeTab === 'paste'
      ? pasteResult?.errors ?? []
      : [];

  const activeWarnings: string[] =
    activeTab === 'upload'
      ? uploadResult?.warnings ?? []
      : activeTab === 'paste'
      ? pasteResult?.warnings ?? []
      : [];

  const activeSkipped =
    activeTab === 'upload'
      ? uploadResult?.skippedRows ?? 0
      : activeTab === 'paste'
      ? pasteResult?.skippedRows ?? 0
      : 0;

  const activeStats =
    activeTab === 'upload'
      ? uploadResult?.stats ?? computeDatasetStats([])
      : activeTab === 'paste'
      ? pasteResult?.stats ?? computeDatasetStats([])
      : manualStats;

  const activeParseResult =
    activeTab === 'upload' ? uploadResult : activeTab === 'paste' ? pasteResult : null;

  const detectedHeaders = activeParseResult?.detectedHeaders ?? [];
  const resolvedMapping = activeParseResult?.resolvedMapping ?? {
    date: '',
    demand: '',
    temperature: '',
    rainfall: '',
    isHoliday: '',
  };
  const needsColumnMapping = Boolean(activeParseResult?.needsColumnMapping);

  const handleMappingChange = (field: keyof ColumnMapping, value: string) => {
    if (activeTab === 'upload') {
      setUploadMapping((prev) => ({
        ...resolvedMapping,
        ...prev,
        [field]: value,
      }));
    } else if (activeTab === 'paste') {
      setPasteMapping((prev) => ({
        ...resolvedMapping,
        ...prev,
        [field]: value,
      }));
    }
  };

  const canSave = activeTab !== 'manage' && datasetName.trim().length > 0 && activeRecords.length > 0;

  const handleSave = () => {
    if (!canSave) return;
    const now = new Date().toISOString();
    const dataset: CustomDataset = {
      id: createDatasetId(),
      name: datasetName.trim(),
      zoneLabel: zoneLabel.trim() || 'Primary Zone',
      sourceType: activeSource,
      createdAt: now,
      updatedAt: now,
      records: activeRecords,
    };
    const saved = onSaveDataset(dataset);
    if (saved) {
      resetInputs();
      onClose();
    }
  };

  const handleDownloadTemplate = () => {
    triggerCsvDownload(SAMPLE_DATASET_CSV, 'aquametrics_sample_template.csv');
  };

  const handleExportSaved = (dataset: CustomDataset) => {
    triggerCsvDownload(
      exportRecordsToCsv(dataset.records),
      `${sanitizeFilename(dataset.name)}.csv`
    );
  };

  const modalTabs: { id: ModalTab; label: string; icon: typeof Upload }[] = [
    { id: 'upload', label: 'Upload File', icon: Upload },
    { id: 'paste', label: 'Paste Data', icon: FileText },
    { id: 'manual', label: 'Manual Entry', icon: Table2 },
    { id: 'manage', label: `Saved (${existingDatasets.length})`, icon: Database },
  ];

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-[1px]"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-labelledby="add-dataset-modal-title"
    >
      <div
        className="flex max-h-[90vh] w-full max-w-3xl flex-col overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-4 border-b border-slate-200 px-6 py-4">
          <div>
            <h2 id="add-dataset-modal-title" className="text-base font-semibold text-slate-900">
              {activeTab === 'manage' ? 'Manage Saved Datasets' : 'Add Water Demand Dataset'}
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Import daily consumption readings to drive forecasts, analysis, and pumping energy estimates. Stored locally in your browser.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 transition-colors hover:bg-slate-100 hover:text-slate-700"
            aria-label="Close modal"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Mode Tabs */}
        <div className="flex items-center justify-between gap-3 border-b border-slate-200 bg-slate-50 px-6">
          <div className="flex gap-1 overflow-x-auto">
            {modalTabs.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => {
                    setActiveTab(tab.id);
                    setPendingDeleteId(null);
                  }}
                  className={`inline-flex shrink-0 items-center gap-1.5 border-b-2 px-3 py-2.5 text-xs font-medium transition-colors ${
                    isActive
                      ? 'border-sky-600 text-sky-700'
                      : 'border-transparent text-slate-500 hover:text-slate-800'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {tab.label}
                </button>
              );
            })}
          </div>
          {activeTab !== 'manage' && (
            <button
              type="button"
              onClick={handleDownloadTemplate}
              className="hidden shrink-0 items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-[11px] font-medium text-slate-700 transition-colors hover:bg-slate-100 sm:inline-flex"
            >
              <Download className="h-3 w-3" />
              Sample CSV
            </button>
          )}
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto px-6 py-5 space-y-5">
          {storageError && (
            <div className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-800">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-red-600" />
              <span>{storageError}</span>
            </div>
          )}

          {activeTab !== 'manage' && (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label htmlFor="dataset-name-input" className="block text-xs font-medium text-slate-700">
                  Dataset Name <span className="text-red-500">*</span>
                </label>
                <input
                  id="dataset-name-input"
                  type="text"
                  value={datasetName}
                  onChange={(e) => setDatasetName(e.target.value)}
                  placeholder="e.g. Hostel B – Spring 2026"
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 placeholder:text-slate-400 focus:border-sky-500 focus:outline-none focus:ring-1 focus:ring-sky-500"
                />
              </div>
              <div>
                <label htmlFor="dataset-zone-input" className="block text-xs font-medium text-slate-700">
                  Zone / Location Label
                </label>
                <input
                  id="dataset-zone-input"
                  type="text"
                  value={zoneLabel}
                  onChange={(e) => setZoneLabel(e.target.value)}
                  placeholder="e.g. Academic Block, Hostel B"
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 placeholder:text-slate-400 focus:border-sky-500 focus:outline-none focus:ring-1 focus:ring-sky-500"
                />
              </div>
            </div>
          )}

          {/* Upload Tab */}
          {activeTab === 'upload' && (
            <div className="space-y-4">
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDragging(false);
                  const file = e.dataTransfer.files?.[0];
                  if (file) loadFile(file);
                }}
                className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition-colors ${
                  isDragging
                    ? 'border-sky-500 bg-sky-50'
                    : 'border-slate-300 bg-slate-50/70 hover:border-slate-400'
                }`}
              >
                <FileSpreadsheet className="h-8 w-8 text-sky-600" />
                <p className="mt-2.5 text-xs font-medium text-slate-900">
                  {uploadedFileName
                    ? `Loaded: ${uploadedFileName}`
                    : 'Drop a CSV or JSON file here, or browse from your device'}
                </p>
                <p className="mt-1 text-[11px] text-slate-500">
                  Required columns: <span className="font-mono text-slate-700">date</span>,{' '}
                  <span className="font-mono text-slate-700">demand_liters</span>. Optional:{' '}
                  <span className="font-mono text-slate-700">temperature</span>,{' '}
                  <span className="font-mono text-slate-700">rainfall_mm</span>,{' '}
                  <span className="font-mono text-slate-700">is_holiday</span>.
                </p>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".csv,.json,.txt"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) loadFile(file);
                    e.target.value = '';
                  }}
                />
                <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3.5 py-1.5 text-xs font-medium text-white transition-colors hover:bg-sky-700"
                  >
                    <Upload className="h-3.5 w-3.5" />
                    {uploadedFileName ? 'Replace File' : 'Choose File'}
                  </button>
                  <button
                    type="button"
                    onClick={handleDownloadTemplate}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 sm:hidden"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Sample CSV
                  </button>
                </div>
              </div>
              {uploadReadError && (
                <p className="text-xs text-red-600">{uploadReadError}</p>
              )}
            </div>
          )}

          {/* Paste Tab */}
          {activeTab === 'paste' && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label htmlFor="paste-dataset-input" className="text-xs font-medium text-slate-700">
                  Paste CSV or JSON rows
                </label>
                <div className="flex items-center gap-2 text-xs">
                  <span className="text-slate-500">Format:</span>
                  <select
                    value={pasteFormat}
                    onChange={(e) => setPasteFormat(e.target.value as 'auto' | 'csv' | 'json')}
                    className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs text-slate-700 focus:border-sky-500 focus:outline-none"
                  >
                    <option value="auto">Auto-detect</option>
                    <option value="csv">CSV</option>
                    <option value="json">JSON</option>
                  </select>
                  <button
                    type="button"
                    onClick={() => {
                      setPasteText(SAMPLE_DATASET_CSV);
                      setPasteFormat('csv');
                      setPasteMapping(undefined);
                      setShowColumnMapper(false);
                      if (!datasetName.trim()) {
                        setDatasetName('Sample Campus Dataset');
                      }
                    }}
                    className="text-xs font-medium text-sky-700 hover:underline"
                  >
                    Load Sample
                  </button>
                </div>
              </div>
              <textarea
                id="paste-dataset-input"
                rows={7}
                value={pasteText}
                onChange={(e) => {
                  setPasteText(e.target.value);
                  setPasteMapping(undefined);
                }}
                placeholder={'date,demand_liters,temperature,rainfall_mm,is_holiday\n2026-04-01,48200,26.5,0,0\n2026-04-02,51400,27.8,,0'}
                className="w-full rounded-lg border border-slate-300 bg-slate-50 px-3 py-2.5 font-mono text-[11px] text-slate-900 placeholder:text-slate-400 focus:border-sky-500 focus:bg-white focus:outline-none focus:ring-1 focus:ring-sky-500"
              />
            </div>
          )}

          {/* Manual Entry Tab */}
          {activeTab === 'manual' && (
            <div className="space-y-4">
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
                <p className="mb-2.5 text-xs font-medium text-slate-800">Add a Daily Reading</p>
                <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5">
                  <div>
                    <label htmlFor="manual-date" className="block text-[11px] text-slate-600">
                      Date
                    </label>
                    <input
                      id="manual-date"
                      type="date"
                      value={manualDate}
                      onChange={(e) => setManualDate(e.target.value)}
                      className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2 py-1.5 text-xs focus:border-sky-500 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label htmlFor="manual-demand" className="block text-[11px] text-slate-600">
                      Demand (L) *
                    </label>
                    <input
                      id="manual-demand"
                      type="number"
                      min={0}
                      step={100}
                      placeholder="48500"
                      value={manualDemand}
                      onChange={(e) => setManualDemand(e.target.value)}
                      className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2 py-1.5 text-xs tabular-nums focus:border-sky-500 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label htmlFor="manual-temp" className="block text-[11px] text-slate-600">
                      Temp (°C)
                    </label>
                    <input
                      id="manual-temp"
                      type="number"
                      step={0.1}
                      placeholder="27.0"
                      value={manualTemp}
                      onChange={(e) => setManualTemp(e.target.value)}
                      className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2 py-1.5 text-xs tabular-nums focus:border-sky-500 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label htmlFor="manual-rain" className="block text-[11px] text-slate-600">
                      Rain (mm)
                    </label>
                    <input
                      id="manual-rain"
                      type="number"
                      min={0}
                      step={0.1}
                      placeholder="blank = —"
                      value={manualRain}
                      onChange={(e) => setManualRain(e.target.value)}
                      className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2 py-1.5 text-xs tabular-nums focus:border-sky-500 focus:outline-none"
                    />
                  </div>
                  <div className="col-span-2 flex items-end justify-between gap-2 sm:col-span-1">
                    <label className="flex items-center gap-1.5 pb-1.5 text-[11px] text-slate-700 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={manualHoliday}
                        onChange={(e) => setManualHoliday(e.target.checked)}
                        className="rounded border-slate-300 accent-sky-600"
                      />
                      Holiday
                    </label>
                    <button
                      type="button"
                      onClick={handleAddManualRow}
                      className="inline-flex shrink-0 items-center gap-1 rounded-md bg-sky-600 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-sky-700"
                    >
                      <Plus className="h-3.5 w-3.5" />
                      Add
                    </button>
                  </div>
                </div>
                {manualError && (
                  <p className="mt-2 text-xs text-red-600">{manualError}</p>
                )}
              </div>

              {manualRows.length > 0 && (
                <div className="overflow-x-auto rounded-lg border border-slate-200">
                  <table className="w-full min-w-[520px] border-collapse text-left text-xs">
                    <thead className="bg-slate-50 text-slate-500">
                      <tr className="border-b border-slate-200">
                        <th className="px-3 py-2 font-medium">Date</th>
                        <th className="px-3 py-2 font-medium">Day</th>
                        <th className="px-3 py-2 text-right font-medium">Demand (L)</th>
                        <th className="px-3 py-2 text-right font-medium">Temp (°C)</th>
                        <th className="px-3 py-2 text-right font-medium">Rain (mm)</th>
                        <th className="px-3 py-2 text-center font-medium">Holiday</th>
                        <th className="px-3 py-2 text-right font-medium">Remove</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {manualRows.map((row) => (
                        <tr key={row.date} className="hover:bg-slate-50">
                          <td className="px-3 py-2 font-medium text-slate-900 tabular-nums">{row.date}</td>
                          <td className="px-3 py-2 text-slate-600">{getDayName(row.dayOfWeek)}</td>
                          <td className="px-3 py-2 text-right font-medium text-slate-900 tabular-nums">
                            {row.demandLiters.toLocaleString()}
                          </td>
                          <td className="px-3 py-2 text-right text-slate-700 tabular-nums">
                            {row.temperature.toFixed(1)}
                          </td>
                          <td className="px-3 py-2 text-right text-slate-500 tabular-nums">
                            {row.rainfallMm === null ? '—' : row.rainfallMm.toFixed(1)}
                          </td>
                          <td className="px-3 py-2 text-center text-slate-600">
                            {row.isHoliday === 1 ? 'Yes' : 'No'}
                          </td>
                          <td className="px-3 py-2 text-right">
                            <button
                              type="button"
                              onClick={() => handleRemoveManualRow(row.date)}
                              className="rounded p-1 text-slate-400 hover:bg-red-50 hover:text-red-600"
                              aria-label={`Remove ${row.date}`}
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {/* Validation & Preview Panel for Upload / Paste / Manual */}
          {activeTab !== 'manage' && (activeRecords.length > 0 || activeErrors.length > 0) && (
            <div className="space-y-3 rounded-xl border border-slate-200 bg-slate-50/60 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-xs font-semibold text-slate-900">
                  {activeRecords.length > 0 ? (
                    <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                  ) : (
                    <AlertTriangle className="h-4 w-4 text-red-600" />
                  )}
                  <span>Validation &amp; Preview</span>
                </div>
                <div className="flex items-center gap-3 text-[11px] text-slate-500 tabular-nums">
                  {activeTab !== 'manual' && detectedHeaders.length > 0 && !needsColumnMapping && (
                    <button
                      type="button"
                      onClick={() => setShowColumnMapper((prev) => !prev)}
                      className="font-medium text-sky-700 hover:underline"
                    >
                      {showColumnMapper ? 'Hide column map' : 'Map columns'}
                    </button>
                  )}
                  <span>
                    {activeStats.count} valid · {activeSkipped} skipped
                    {activeTab !== 'manual' ? ` · ${activeSource.toUpperCase()}` : ''}
                  </span>
                </div>
              </div>

              {activeTab !== 'manual' &&
                detectedHeaders.length > 0 &&
                (needsColumnMapping || showColumnMapper) && (
                  <div className="rounded-lg border border-sky-200 bg-white p-3 space-y-2.5">
                    <div className="flex items-center justify-between gap-2">
                      <p className="text-[11px] font-semibold text-slate-800">
                        Map Your Columns
                      </p>
                      <button
                        type="button"
                        onClick={() => {
                          if (activeTab === 'upload') setUploadMapping(undefined);
                          if (activeTab === 'paste') setPasteMapping(undefined);
                        }}
                        className="text-[11px] font-medium text-sky-700 hover:underline"
                      >
                        Reset auto-detect
                      </button>
                    </div>
                    <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5 text-[11px]">
                      {(
                        [
                          { field: 'date', label: 'Date *', required: true },
                          { field: 'demand', label: 'Demand (L) *', required: true },
                          { field: 'temperature', label: 'Temp (°C)', required: false },
                          { field: 'rainfall', label: 'Rainfall (mm)', required: false },
                          { field: 'isHoliday', label: 'Holiday', required: false },
                        ] as { field: keyof ColumnMapping; label: string; required: boolean }[]
                      ).map(({ field, label, required }) => (
                        <div key={field}>
                          <label
                            htmlFor={`col-map-${field}`}
                            className={`block font-medium ${
                              required && !resolvedMapping[field]
                                ? 'text-red-600'
                                : 'text-slate-600'
                            }`}
                          >
                            {label}
                          </label>
                          <select
                            id={`col-map-${field}`}
                            value={resolvedMapping[field]}
                            onChange={(e) => handleMappingChange(field, e.target.value)}
                            className={`mt-1 w-full rounded-md border bg-white px-2 py-1 text-[11px] text-slate-800 focus:border-sky-500 focus:outline-none ${
                              required && !resolvedMapping[field]
                                ? 'border-red-300'
                                : 'border-slate-300'
                            }`}
                          >
                            <option value="">{required ? '— Select —' : '— None —'}</option>
                            {detectedHeaders.map((header) => (
                              <option key={header} value={header}>
                                {header}
                              </option>
                            ))}
                          </select>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

              {activeStats.count > 0 && (
                <div className="grid grid-cols-2 gap-3 border-y border-slate-200 py-3 text-xs sm:grid-cols-4">
                  <div>
                    <p className="text-[11px] text-slate-500">Date Range</p>
                    <p className="mt-0.5 font-medium text-slate-900 tabular-nums">
                      {activeStats.startDate} → {activeStats.endDate}
                    </p>
                  </div>
                  <div>
                    <p className="text-[11px] text-slate-500">Avg Demand</p>
                    <p className="mt-0.5 font-medium text-slate-900 tabular-nums">
                      {activeStats.avgDemand.toLocaleString()} L/d
                    </p>
                  </div>
                  <div>
                    <p className="text-[11px] text-slate-500">Min / Max</p>
                    <p className="mt-0.5 font-medium text-slate-900 tabular-nums">
                      {activeStats.minDemand.toLocaleString()} – {activeStats.maxDemand.toLocaleString()} L
                    </p>
                  </div>
                  <div>
                    <p className="text-[11px] text-slate-500">Missing Rainfall</p>
                    <p className="mt-0.5 font-medium text-slate-900 tabular-nums">
                      {activeStats.missingRainfallCount} rows (kept null)
                    </p>
                  </div>
                </div>
              )}

              {activeWarnings.length > 0 && (
                <div className="space-y-1 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-[11px] text-amber-900">
                  {activeWarnings.map((warning) => (
                    <p key={warning}>{warning}</p>
                  ))}
                </div>
              )}

              {activeErrors.length > 0 && (
                <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-[11px] text-red-800">
                  <p className="font-semibold">
                    {activeErrors.length} validation {activeErrors.length === 1 ? 'issue' : 'issues'}:
                  </p>
                  <ul className="mt-1 list-disc space-y-0.5 pl-4">
                    {activeErrors.slice(0, 6).map((err, i) => (
                      <li key={`${err}-${i}`}>{err}</li>
                    ))}
                  </ul>
                  {activeErrors.length > 6 && (
                    <p className="mt-1 text-red-700">
                      + {activeErrors.length - 6} more skipped rows
                    </p>
                  )}
                </div>
              )}

              {activeTab !== 'manual' && activeRecords.length > 0 && (
                <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
                  <table className="w-full min-w-[480px] border-collapse text-left text-[11px]">
                    <thead className="bg-slate-50 text-slate-500">
                      <tr className="border-b border-slate-200">
                        <th className="px-3 py-1.5 font-medium">Date</th>
                        <th className="px-3 py-1.5 font-medium">Day</th>
                        <th className="px-3 py-1.5 text-right font-medium">Demand (L)</th>
                        <th className="px-3 py-1.5 text-right font-medium">Temp (°C)</th>
                        <th className="px-3 py-1.5 text-right font-medium">Rain (mm)</th>
                        <th className="px-3 py-1.5 text-center font-medium">Holiday</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {activeRecords.slice(0, 5).map((r) => (
                        <tr key={r.date}>
                          <td className="px-3 py-1.5 font-medium text-slate-900 tabular-nums">{r.date}</td>
                          <td className="px-3 py-1.5 text-slate-600">{getDayName(r.dayOfWeek)}</td>
                          <td className="px-3 py-1.5 text-right font-medium text-slate-900 tabular-nums">
                            {r.demandLiters.toLocaleString()}
                          </td>
                          <td className="px-3 py-1.5 text-right text-slate-700 tabular-nums">
                            {r.temperature.toFixed(1)}
                          </td>
                          <td className="px-3 py-1.5 text-right text-slate-500 tabular-nums">
                            {r.rainfallMm === null ? '—' : r.rainfallMm.toFixed(1)}
                          </td>
                          <td className="px-3 py-1.5 text-center text-slate-600">
                            {r.isHoliday === 1 ? 'Yes' : 'No'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {activeRecords.length > 5 && (
                    <p className="border-t border-slate-100 px-3 py-1.5 text-[11px] text-slate-500">
                      Showing first 5 of {activeRecords.length} validated rows (sorted chronologically).
                    </p>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Saved Datasets Management Tab */}
          {activeTab === 'manage' && (
            <div className="space-y-3">
              {existingDatasets.length === 0 ? (
                <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50 py-10 text-center">
                  <Database className="mx-auto h-7 w-7 text-slate-400" />
                  <p className="mt-2 text-xs font-medium text-slate-800">No saved datasets yet</p>
                  <p className="mt-1 text-[11px] text-slate-500">
                    Upload a CSV/JSON file, paste rows, or enter readings manually to get started.
                  </p>
                  <button
                    type="button"
                    onClick={() => setActiveTab('upload')}
                    className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-sky-700"
                  >
                    <Plus className="h-3.5 w-3.5" />
                    Add Your First Dataset
                  </button>
                </div>
              ) : (
                <div className="divide-y divide-slate-200 rounded-xl border border-slate-200 bg-white">
                  {existingDatasets.map((ds) => {
                    const stats = computeDatasetStats(ds.records);
                    const isActive = ds.id === activeDatasetId;
                    const isConfirming = pendingDeleteId === ds.id;
                    return (
                      <div
                        key={ds.id}
                        className="flex flex-wrap items-center justify-between gap-3 px-4 py-3.5"
                      >
                        <div className="min-w-0">
                          <div className="flex items-center gap-2">
                            <p className="truncate text-xs font-semibold text-slate-900">{ds.name}</p>
                            {isActive && (
                              <span className="text-[11px] font-medium text-sky-700">Active</span>
                            )}
                          </div>
                          <p className="mt-0.5 text-[11px] text-slate-500 tabular-nums">
                            {ds.zoneLabel} · {ds.sourceType.toUpperCase()} · {stats.count} days ·{' '}
                            {stats.startDate} to {stats.endDate} · Avg {stats.avgDemand.toLocaleString()} L/d
                          </p>
                        </div>
                        <div className="flex items-center gap-1.5">
                          {isConfirming ? (
                            <>
                              <button
                                type="button"
                                onClick={() => {
                                  onDeleteDataset(ds.id);
                                  setPendingDeleteId(null);
                                }}
                                className="rounded-md bg-red-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-red-700"
                              >
                                Confirm Delete
                              </button>
                              <button
                                type="button"
                                onClick={() => setPendingDeleteId(null)}
                                className="rounded-md border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-600 hover:bg-slate-50"
                              >
                                Cancel
                              </button>
                            </>
                          ) : (
                            <>
                              <button
                                type="button"
                                onClick={() => {
                                  onSelectDataset(ds.id);
                                  onClose();
                                }}
                                className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors ${
                                  isActive
                                    ? 'border border-sky-200 bg-sky-50 text-sky-700'
                                    : 'bg-sky-600 text-white hover:bg-sky-700'
                                }`}
                              >
                                {isActive ? 'Using' : 'Use'}
                              </button>
                              <button
                                type="button"
                                onClick={() => handleExportSaved(ds)}
                                className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
                                title="Export CSV"
                              >
                                <Download className="h-3 w-3" />
                                CSV
                              </button>
                              <button
                                type="button"
                                onClick={() => setPendingDeleteId(ds.id)}
                                className="rounded-md border border-slate-200 bg-white p-1.5 text-slate-500 hover:border-red-200 hover:bg-red-50 hover:text-red-600"
                                aria-label={`Delete ${ds.name}`}
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            </>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between gap-3 border-t border-slate-200 bg-slate-50 px-6 py-3.5">
          <p className="text-[11px] text-slate-500">
            {activeTab === 'manage'
              ? `${existingDatasets.length} custom ${existingDatasets.length === 1 ? 'dataset' : 'datasets'} saved locally.`
              : !datasetName.trim()
              ? 'Enter a dataset name to save.'
              : activeRecords.length === 0
              ? 'Add at least 1 valid daily record.'
              : `Ready to save ${activeRecords.length} daily ${activeRecords.length === 1 ? 'record' : 'records'}.`}
          </p>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-slate-300 bg-white px-3.5 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100"
            >
              {activeTab === 'manage' ? 'Done' : 'Cancel'}
            </button>
            {activeTab !== 'manage' && (
              <button
                type="button"
                disabled={!canSave}
                onClick={handleSave}
                className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-4 py-1.5 text-xs font-medium text-white transition-colors hover:bg-sky-700 disabled:cursor-not-allowed disabled:bg-slate-300"
              >
                <Plus className="h-3.5 w-3.5" />
                Save &amp; Load Dataset
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
