import type { DailyRecord } from '../data/notebookData';

export type CustomDatasetSource = 'csv' | 'json' | 'manual';

export interface CustomDataset {
  id: string;
  name: string;
  zoneLabel: string;
  sourceType: CustomDatasetSource;
  createdAt: string;
  updatedAt: string;
  records: DailyRecord[];
}

export interface DatasetStats {
  count: number;
  startDate: string | null;
  endDate: string | null;
  avgDemand: number;
  minDemand: number;
  maxDemand: number;
  missingRainfallCount: number;
  holidayCount: number;
}

export interface ColumnMapping {
  date: string;
  demand: string;
  temperature: string;
  rainfall: string;
  isHoliday: string;
}

export interface ParseResult {
  detectedFormat: 'csv' | 'json';
  records: DailyRecord[];
  errors: string[];
  warnings: string[];
  skippedRows: number;
  stats: DatasetStats;
  detectedHeaders: string[];
  resolvedMapping: ColumnMapping;
  needsColumnMapping: boolean;
}

export interface ManualRecordInput {
  date: string;
  demandLiters: string;
  temperature: string;
  rainfallMm: string;
  isHoliday: boolean;
}

export const CUSTOM_DATASETS_STORAGE_KEY = 'aquametrics_custom_datasets_v1';

export const SAMPLE_DATASET_CSV = [
  'date,demand_liters,temperature,rainfall_mm,is_holiday',
  '2026-04-01,48200,26.5,0,0',
  '2026-04-02,51400,27.8,,0',
  '2026-04-03,49900,28.1,2.4,0',
  '2026-04-04,44100,25.6,6.0,0',
  '2026-04-05,43600,24.9,0,0',
  '2026-04-06,52300,29.2,,0',
  '2026-04-07,53800,30.1,0,0',
  '2026-04-08,32400,27.0,0,1',
  '2026-04-09,51900,28.4,1.2,0',
  '2026-04-10,50600,27.3,,0',
  '2026-04-11,45200,26.8,0,0',
  '2026-04-12,44700,26.2,3.5,0',
  '2026-04-13,52900,29.5,0,0',
  '2026-04-14,54100,30.6,,0',
].join('\n');

const EMPTY_MAPPING: ColumnMapping = {
  date: '',
  demand: '',
  temperature: '',
  rainfall: '',
  isHoliday: '',
};

const DATE_ALIASES = new Set([
  'date',
  'day',
  'dt',
  'ds',
  'timestamp',
  'datetime',
  'recorddate',
  'readingdate',
  'waterdate',
  'logdate',
  'entrydate',
  'observationdate',
  'recordedat',
  'recordedon',
  'createdat',
  'period',
  'time',
  'calendardate',
]);

const DEMAND_ALIASES = new Set([
  'demandliters',
  'demandlitres',
  'demandl',
  'demand',
  'waterdemand',
  'waterdemandliters',
  'waterdemandlitres',
  'dailydemand',
  'totaldemand',
  'consumption',
  'consumptionliters',
  'consumptionlitres',
  'consumptionl',
  'waterconsumption',
  'dailyconsumption',
  'totalconsumption',
  'usage',
  'usageliters',
  'usagelitres',
  'waterusage',
  'waterused',
  'volume',
  'volumeliters',
  'volumelitres',
  'liters',
  'litres',
  'actualliters',
  'predictedliters',
  'watersupply',
  'supply',
  'flow',
  'waterflow',
  'meterreading',
  'reading',
  'value',
  'quantity',
  'qty',
  'y',
]);

const TEMP_ALIASES = new Set([
  'temperature',
  'temperaturec',
  'temperaturef',
  'temp',
  'tempc',
  'tempf',
  'maxtemp',
  'mintemp',
  'avgtemp',
  'meantemp',
  'weather',
]);

const RAIN_ALIASES = new Set([
  'rainfallmm',
  'rainfall',
  'rainmm',
  'rain',
  'precipitation',
  'precipitationmm',
  'precip',
  'precipmm',
]);

const HOLIDAY_ALIASES = new Set([
  'isholiday',
  'holiday',
  'holidayflag',
  'publicholiday',
  'holidays',
]);

function normalizeKey(raw: string): string {
  return raw.toLowerCase().replace(/[^a-z0-9]/g, '');
}

function normalizeKeyWithoutUnits(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/\([^)]*\)/g, '')
    .replace(/\[[^\]]*\]/g, '')
    .replace(/[^a-z0-9]/g, '');
}

function stripBom(text: string): string {
  return text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
}

function toPythonWeekday(jsUtcDay: number): number {
  return (jsUtcDay + 6) % 7;
}

export function deriveDateFields(isoDate: string): { dayOfWeek: number; month: number } {
  const [year, month, day] = isoDate.split('-').map(Number);
  const utc = new Date(Date.UTC(year, month - 1, day));
  return {
    dayOfWeek: toPythonWeekday(utc.getUTCDay()),
    month: utc.getUTCMonth() + 1,
  };
}

function isValidCalendarDate(year: number, month: number, day: number): boolean {
  if (!Number.isInteger(year) || !Number.isInteger(month) || !Number.isInteger(day)) return false;
  if (year < 1900 || year > 2200 || month < 1 || month > 12 || day < 1 || day > 31) return false;
  const dt = new Date(Date.UTC(year, month - 1, day));
  return (
    dt.getUTCFullYear() === year &&
    dt.getUTCMonth() + 1 === month &&
    dt.getUTCDate() === day
  );
}

export function normalizeDateString(raw: unknown): string | null {
  if (typeof raw !== 'string' && typeof raw !== 'number') return null;
  const text = String(raw).trim();
  if (!text) return null;

  // YYYY-MM-DD or YYYY/MM/DD (with optional time suffix)
  const isoMatch = text.match(/^(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:[T\s].*)?$/);
  if (isoMatch) {
    const year = Number(isoMatch[1]);
    const month = Number(isoMatch[2]);
    const day = Number(isoMatch[3]);
    if (!isValidCalendarDate(year, month, day)) return null;
    return `${String(year).padStart(4, '0')}-${String(month).padStart(2, '0')}-${String(day).padStart(2, '0')}`;
  }

  // DD-MM-YYYY or DD/MM/YYYY (or MM/DD/YYYY when second part > 12)
  const dmyMatch = text.match(/^(\d{1,2})[-/](\d{1,2})[-/](\d{4})$/);
  if (dmyMatch) {
    const first = Number(dmyMatch[1]);
    const second = Number(dmyMatch[2]);
    const year = Number(dmyMatch[3]);
    let day = first;
    let month = second;
    if (second > 12 && first <= 12) {
      month = first;
      day = second;
    }
    if (!isValidCalendarDate(year, month, day)) return null;
    return `${String(year).padStart(4, '0')}-${String(month).padStart(2, '0')}-${String(day).padStart(2, '0')}`;
  }

  // Fallback for textual dates like "Jan 1, 2026"
  const parsed = new Date(text);
  if (Number.isNaN(parsed.getTime())) return null;
  const year = parsed.getUTCFullYear();
  const month = parsed.getUTCMonth() + 1;
  const day = parsed.getUTCDate();
  if (!isValidCalendarDate(year, month, day)) return null;
  return `${String(year).padStart(4, '0')}-${String(month).padStart(2, '0')}-${String(day).padStart(2, '0')}`;
}

function parseOptionalNumber(raw: unknown): number | null | 'invalid' {
  if (raw === null || raw === undefined) return null;
  if (typeof raw === 'number') {
    return Number.isFinite(raw) ? raw : 'invalid';
  }
  const cleaned = String(raw).trim().replace(/,/g, '');
  if (!cleaned || cleaned === '-' || cleaned === '—' || cleaned.toLowerCase() === 'null' || cleaned.toLowerCase() === 'na' || cleaned.toLowerCase() === 'n/a') {
    return null;
  }
  const num = Number(cleaned);
  return Number.isFinite(num) ? num : 'invalid';
}

function parseHolidayFlag(raw: unknown): 0 | 1 | 'invalid' {
  if (raw === null || raw === undefined || raw === '') return 0;
  if (typeof raw === 'boolean') return raw ? 1 : 0;
  if (typeof raw === 'number') {
    if (raw === 1) return 1;
    if (raw === 0) return 0;
    return 'invalid';
  }
  const text = String(raw).trim().toLowerCase();
  if (!text || text === '0' || text === 'false' || text === 'no' || text === 'n') return 0;
  if (text === '1' || text === 'true' || text === 'yes' || text === 'y') return 1;
  return 'invalid';
}

function detectDelimiter(rawText: string): string {
  const sampleLines = stripBom(rawText)
    .split(/\r\n|\n|\r/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0)
    .slice(0, 8);

  if (sampleLines.length === 0) return ',';

  const candidates = [',', '\t', ';', '|'];
  let bestDelim = ',';
  let bestScore = -1;

  for (const delim of candidates) {
    const counts = sampleLines.map((line) => {
      let count = 0;
      let inQuotes = false;
      for (let i = 0; i < line.length; i += 1) {
        const ch = line[i];
        if (ch === '"') {
          if (inQuotes && line[i + 1] === '"') {
            i += 1;
          } else {
            inQuotes = !inQuotes;
          }
        } else if (!inQuotes && ch === delim) {
          count += 1;
        }
      }
      return count;
    });

    const minCount = Math.min(...counts);
    const totalCount = counts.reduce((sum, c) => sum + c, 0);
    if (totalCount === 0) continue;

    // Prefer delimiters present consistently across sample lines
    const nonZeroLines = counts.filter((c) => c > 0).length;
    const score = nonZeroLines * 10 + (minCount > 0 ? 5 : 0) + totalCount * 0.1;
    if (score > bestScore) {
      bestScore = score;
      bestDelim = delim;
    }
  }

  return bestDelim;
}

export function parseCsvMatrix(rawText: string, delimiter?: string): string[][] {
  const text = stripBom(rawText);
  const sep = delimiter ?? detectDelimiter(text);
  const rows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let inQuotes = false;

  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];

    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
      continue;
    }

    if (ch === '"') {
      inQuotes = true;
    } else if (ch === sep) {
      row.push(field.trim());
      field = '';
    } else if (ch === '\r') {
      if (text[i + 1] === '\n') i += 1;
      row.push(field.trim());
      field = '';
      if (row.some((cell) => cell.length > 0)) {
        rows.push(row);
      }
      row = [];
    } else if (ch === '\n') {
      row.push(field.trim());
      field = '';
      if (row.some((cell) => cell.length > 0)) {
        rows.push(row);
      }
      row = [];
    } else {
      field += ch;
    }
  }

  row.push(field.trim());
  if (row.some((cell) => cell.length > 0)) {
    rows.push(row);
  }
  return rows;
}

export function computeDatasetStats(records: DailyRecord[]): DatasetStats {
  if (records.length === 0) {
    return {
      count: 0,
      startDate: null,
      endDate: null,
      avgDemand: 0,
      minDemand: 0,
      maxDemand: 0,
      missingRainfallCount: 0,
      holidayCount: 0,
    };
  }

  let sum = 0;
  let min = Infinity;
  let max = -Infinity;
  let missingRainfallCount = 0;
  let holidayCount = 0;

  for (const r of records) {
    sum += r.demandLiters;
    if (r.demandLiters < min) min = r.demandLiters;
    if (r.demandLiters > max) max = r.demandLiters;
    if (r.rainfallMm === null) missingRainfallCount += 1;
    if (r.isHoliday === 1) holidayCount += 1;
  }

  return {
    count: records.length,
    startDate: records[0].date,
    endDate: records[records.length - 1].date,
    avgDemand: Math.round(sum / records.length),
    minDemand: Math.round(min),
    maxDemand: Math.round(max),
    missingRainfallCount,
    holidayCount,
  };
}

function matchesAlias(key: string, aliases: Set<string>): boolean {
  const full = normalizeKey(key);
  const stripped = normalizeKeyWithoutUnits(key);
  return aliases.has(full) || (stripped.length > 0 && aliases.has(stripped));
}

function findColumnKeys(
  keys: string[],
  aliases: Set<string>,
  substringPatterns: string[] = [],
  excludePatterns: string[] = []
): string[] {
  const exact = keys.filter((key) => matchesAlias(key, aliases));
  if (exact.length > 0 || substringPatterns.length === 0) {
    return exact;
  }

  return keys.filter((key) => {
    const normalized = normalizeKeyWithoutUnits(key) || normalizeKey(key);
    if (!normalized) return false;
    if (excludePatterns.some((ex) => normalized.includes(ex))) return false;
    return substringPatterns.some((pat) => normalized.includes(pat));
  });
}

function getFirstPresentValue(obj: Record<string, unknown>, keys: string[]): unknown {
  for (const key of keys) {
    if (Object.prototype.hasOwnProperty.call(obj, key)) {
      const val = obj[key];
      if (val !== undefined) return val;
    }
  }
  return undefined;
}

function looksLikeDataRow(cells: string[]): boolean {
  if (cells.length < 2) return false;
  const hasDate = normalizeDateString(cells[0]) !== null;
  if (!hasDate) return false;
  const secondNum = parseOptionalNumber(cells[1]);
  return typeof secondNum === 'number' && secondNum >= 0;
}

function findHeaderRowIndex(matrix: string[][]): number {
  const scanLimit = Math.min(matrix.length, 6);
  for (let i = 0; i < scanLimit; i += 1) {
    const row = matrix[i].filter((cell) => cell.length > 0);
    if (row.length < 2) continue;
    const hasDateAlias = row.some((cell) => matchesAlias(cell, DATE_ALIASES));
    const hasDemandAlias = row.some((cell) => matchesAlias(cell, DEMAND_ALIASES));
    if (hasDateAlias || hasDemandAlias) {
      return i;
    }
  }
  return 0;
}

function buildValidatedRecords(
  rawObjects: Record<string, unknown>[],
  detectedFormat: 'csv' | 'json',
  rowOffset: number,
  overrideMapping?: Partial<ColumnMapping>,
  extraWarnings: string[] = []
): ParseResult {
  const errors: string[] = [];
  const warnings: string[] = [...extraWarnings];

  if (rawObjects.length === 0) {
    return {
      detectedFormat,
      records: [],
      errors: ['No data rows found. Provide a header and at least one daily record.'],
      warnings,
      skippedRows: 0,
      stats: computeDatasetStats([]),
      detectedHeaders: [],
      resolvedMapping: { ...EMPTY_MAPPING },
      needsColumnMapping: false,
    };
  }

  const allKeys = Array.from(
    new Set(rawObjects.flatMap((obj) => Object.keys(obj)))
  );

  const autoDateKeys = findColumnKeys(allKeys, DATE_ALIASES, ['date', 'timestamp'], ['update', 'lag', 'gap', 'id']);
  const autoDemandKeys = findColumnKeys(
    allKeys,
    DEMAND_ALIASES,
    ['demand', 'consum', 'liter', 'litre', 'usage', 'volume', 'flow'],
    ['lag', 'roll', 'diff', 'std', 'mean', 'pct', 'percent', 'holiday', 'rain', 'temp', 'id', 'name', 'type', 'origin', 'factor']
  );
  const autoTempKeys = findColumnKeys(allKeys, TEMP_ALIASES, ['temp'], ['lag', 'roll', 'std', 'mean']);
  const autoRainKeys = findColumnKeys(allKeys, RAIN_ALIASES, ['rain', 'precip'], ['lag', 'roll', 'israin']);
  const autoHolidayKeys = findColumnKeys(allKeys, HOLIDAY_ALIASES, ['holiday'], ['lag', 'name']);

  const pickKeys = (overrideVal: string | undefined, autoKeys: string[]): string[] => {
    if (overrideVal !== undefined) {
      return overrideVal && allKeys.includes(overrideVal) ? [overrideVal] : [];
    }
    return autoKeys;
  };

  const dateKeys = pickKeys(overrideMapping?.date, autoDateKeys);
  const demandKeys = pickKeys(overrideMapping?.demand, autoDemandKeys);
  const tempKeys = pickKeys(overrideMapping?.temperature, autoTempKeys);
  const rainKeys = pickKeys(overrideMapping?.rainfall, autoRainKeys);
  const holidayKeys = pickKeys(overrideMapping?.isHoliday, autoHolidayKeys);

  const resolvedMapping: ColumnMapping = {
    date: dateKeys[0] ?? '',
    demand: demandKeys[0] ?? '',
    temperature: tempKeys[0] ?? '',
    rainfall: rainKeys[0] ?? '',
    isHoliday: holidayKeys[0] ?? '',
  };

  if (dateKeys.length === 0) {
    errors.push('Missing required "date" column (e.g. date, day, timestamp).');
  }
  if (demandKeys.length === 0) {
    errors.push('Missing required "demand_liters" column (e.g. demand_liters, demand, consumption).');
  }
  if (dateKeys.length === 0 || demandKeys.length === 0) {
    if (allKeys.length > 0) {
      warnings.push(
        `Detected columns: ${allKeys.slice(0, 8).map((k) => `"${k}"`).join(', ')}${allKeys.length > 8 ? ` (+${allKeys.length - 8} more)` : ''}. Map them below to continue.`
      );
    }
    return {
      detectedFormat,
      records: [],
      errors,
      warnings,
      skippedRows: rawObjects.length,
      stats: computeDatasetStats([]),
      detectedHeaders: allKeys,
      resolvedMapping,
      needsColumnMapping: true,
    };
  }

  if (tempKeys.length === 0) {
    warnings.push('No temperature column detected; defaulting temperature to 25.0°C.');
  }
  if (rainKeys.length === 0) {
    warnings.push('No rainfall column detected; rainfall values kept blank (null).');
  }

  const byDate = new Map<string, DailyRecord>();
  let skippedRows = 0;
  let duplicateCount = 0;
  let defaultedTempCount = 0;

  rawObjects.forEach((obj, idx) => {
    const rowNum = idx + rowOffset;
    const rawDate = getFirstPresentValue(obj, dateKeys);
    const isoDate = normalizeDateString(rawDate);
    if (!isoDate) {
      errors.push(`Row ${rowNum}: Invalid or missing date "${String(rawDate ?? '')}".`);
      skippedRows += 1;
      return;
    }

    const rawDemand = getFirstPresentValue(obj, demandKeys);
    const demandVal = parseOptionalNumber(rawDemand);
    if (demandVal === null || demandVal === 'invalid' || demandVal < 0) {
      errors.push(`Row ${rowNum} (${isoDate}): Demand must be a non-negative number.`);
      skippedRows += 1;
      return;
    }

    let temperature = 25.0;
    if (tempKeys.length > 0) {
      const rawTemp = getFirstPresentValue(obj, tempKeys);
      const tempVal = parseOptionalNumber(rawTemp);
      if (tempVal === 'invalid') {
        errors.push(`Row ${rowNum} (${isoDate}): Invalid temperature "${String(rawTemp ?? '')}".`);
        skippedRows += 1;
        return;
      }
      if (tempVal === null) {
        defaultedTempCount += 1;
      } else {
        temperature = Math.round(tempVal * 10) / 10;
      }
    }

    let rainfallMm: number | null = null;
    if (rainKeys.length > 0) {
      const rawRain = getFirstPresentValue(obj, rainKeys);
      const rainVal = parseOptionalNumber(rawRain);
      if (rainVal === 'invalid' || (rainVal !== null && rainVal < 0)) {
        errors.push(`Row ${rowNum} (${isoDate}): Rainfall must be blank or a non-negative number.`);
        skippedRows += 1;
        return;
      }
      rainfallMm = rainVal === null ? null : Math.round(rainVal * 10) / 10;
    }

    let isHoliday: 0 | 1 = 0;
    if (holidayKeys.length > 0) {
      const rawHoliday = getFirstPresentValue(obj, holidayKeys);
      const holidayVal = parseHolidayFlag(rawHoliday);
      if (holidayVal === 'invalid') {
        errors.push(`Row ${rowNum} (${isoDate}): Holiday must be 0/1, true/false, or yes/no.`);
        skippedRows += 1;
        return;
      }
      isHoliday = holidayVal;
    }

    if (byDate.has(isoDate)) {
      duplicateCount += 1;
    }

    const { dayOfWeek, month } = deriveDateFields(isoDate);
    byDate.set(isoDate, {
      date: isoDate,
      demandLiters: Math.round(demandVal),
      temperature,
      rainfallMm,
      isHoliday,
      dayOfWeek,
      month,
    });
  });

  if (duplicateCount > 0) {
    warnings.push(
      `${duplicateCount} duplicate ${duplicateCount === 1 ? 'date was' : 'dates were'} found; the latest entry per date was kept.`
    );
  }
  if (tempKeys.length > 0 && defaultedTempCount > 0) {
    warnings.push(
      `${defaultedTempCount} ${defaultedTempCount === 1 ? 'row had' : 'rows had'} blank temperature; defaulted to 25.0°C.`
    );
  }

  const records = Array.from(byDate.values()).sort((a, b) => a.date.localeCompare(b.date));
  const stats = computeDatasetStats(records);

  if (stats.missingRainfallCount > 0 && rainKeys.length > 0) {
    warnings.push(
      `${stats.missingRainfallCount} ${stats.missingRainfallCount === 1 ? 'row has' : 'rows have'} blank rainfall preserved as null (—).`
    );
  }

  return {
    detectedFormat,
    records,
    errors,
    warnings,
    skippedRows,
    stats,
    detectedHeaders: allKeys,
    resolvedMapping,
    needsColumnMapping: false,
  };
}

export function parseDatasetInput(
  rawText: string,
  format: 'auto' | 'csv' | 'json' = 'auto',
  overrideMapping?: Partial<ColumnMapping>
): ParseResult {
  const cleaned = stripBom(rawText).trim();
  if (!cleaned) {
    return {
      detectedFormat: format === 'json' ? 'json' : 'csv',
      records: [],
      errors: [],
      warnings: [],
      skippedRows: 0,
      stats: computeDatasetStats([]),
      detectedHeaders: [],
      resolvedMapping: { ...EMPTY_MAPPING },
      needsColumnMapping: false,
    };
  }

  const effectiveFormat: 'csv' | 'json' =
    format === 'auto'
      ? cleaned.startsWith('[') || cleaned.startsWith('{')
        ? 'json'
        : 'csv'
      : format;

  if (effectiveFormat === 'json') {
    try {
      const parsed: unknown = JSON.parse(cleaned);
      let rows: unknown[] | null = null;
      if (Array.isArray(parsed)) {
        rows = parsed;
      } else if (parsed && typeof parsed === 'object') {
        const obj = parsed as Record<string, unknown>;
        if (Array.isArray(obj.records)) {
          rows = obj.records;
        } else if (Array.isArray(obj.data)) {
          rows = obj.data;
        } else if (Array.isArray(obj.rows)) {
          rows = obj.rows;
        } else {
          // Support columnar JSON: { date: [...], demand_liters: [...] }
          const arrayEntries = Object.entries(obj).filter(([, v]) => Array.isArray(v));
          if (arrayEntries.length >= 2) {
            const length = Math.max(...arrayEntries.map(([, v]) => (v as unknown[]).length));
            rows = Array.from({ length }, (_, idx) => {
              const record: Record<string, unknown> = {};
              for (const [key, value] of arrayEntries) {
                record[key] = (value as unknown[])[idx];
              }
              return record;
            });
          }
        }
      }
      if (!rows) {
        return {
          detectedFormat: 'json',
          records: [],
          errors: ['JSON must be an array of record objects, or an object with a "records" array.'],
          warnings: [],
          skippedRows: 0,
          stats: computeDatasetStats([]),
          detectedHeaders: [],
          resolvedMapping: { ...EMPTY_MAPPING },
          needsColumnMapping: false,
        };
      }
      const objectRows = rows.filter(
        (item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object' && !Array.isArray(item)
      );
      const nonObjectCount = rows.length - objectRows.length;
      const result = buildValidatedRecords(objectRows, 'json', 1, overrideMapping);
      if (nonObjectCount > 0) {
        result.errors.unshift(`${nonObjectCount} non-object JSON entries were skipped.`);
        result.skippedRows += nonObjectCount;
      }
      return result;
    } catch {
      return {
        detectedFormat: 'json',
        records: [],
        errors: ['Invalid JSON syntax. Check commas, quotes, and brackets.'],
        warnings: [],
        skippedRows: 0,
        stats: computeDatasetStats([]),
        detectedHeaders: [],
        resolvedMapping: { ...EMPTY_MAPPING },
        needsColumnMapping: false,
      };
    }
  }

  const delimiter = detectDelimiter(cleaned);
  const matrix = parseCsvMatrix(cleaned, delimiter);
  if (matrix.length === 0) {
    return {
      detectedFormat: 'csv',
      records: [],
      errors: ['CSV must include a header row and at least one data row.'],
      warnings: [],
      skippedRows: 0,
      stats: computeDatasetStats([]),
      detectedHeaders: [],
      resolvedMapping: { ...EMPTY_MAPPING },
      needsColumnMapping: false,
    };
  }

  const extraWarnings: string[] = [];
  if (delimiter === '\t') {
    extraWarnings.push('Tab-delimited data detected and parsed automatically.');
  } else if (delimiter === ';') {
    extraWarnings.push('Semicolon-delimited data detected and parsed automatically.');
  } else if (delimiter === '|') {
    extraWarnings.push('Pipe-delimited data detected and parsed automatically.');
  }

  // Handle headerless CSV/TSV (e.g. rows pasted directly from Excel/Sheets without a header)
  const firstRowLooksHeaderless = looksLikeDataRow(matrix[0]);
  if (firstRowLooksHeaderless) {
    const defaultPositional = ['date', 'demand_liters', 'temperature', 'rainfall_mm', 'is_holiday'];
    const maxCols = Math.max(...matrix.map((r) => r.length));
    const headers = Array.from({ length: maxCols }, (_, idx) =>
      defaultPositional[idx] ?? `column_${idx + 1}`
    );
    const rawObjects = matrix.map((cells) => {
      const obj: Record<string, unknown> = {};
      headers.forEach((header, idx) => {
        obj[header] = cells[idx] ?? '';
      });
      return obj;
    });
    extraWarnings.push(
      'No header row detected; columns were automatically mapped in order as date, demand_liters, temperature, rainfall_mm, is_holiday.'
    );
    return buildValidatedRecords(rawObjects, 'csv', 1, overrideMapping, extraWarnings);
  }

  if (matrix.length < 2) {
    return {
      detectedFormat: 'csv',
      records: [],
      errors: ['CSV must include a header row and at least one data row.'],
      warnings: extraWarnings,
      skippedRows: 0,
      stats: computeDatasetStats([]),
      detectedHeaders: matrix[0].filter(Boolean),
      resolvedMapping: { ...EMPTY_MAPPING },
      needsColumnMapping: false,
    };
  }

  const headerIdx = findHeaderRowIndex(matrix);
  if (headerIdx > 0) {
    extraWarnings.push(
      `Skipped ${headerIdx} preamble ${headerIdx === 1 ? 'line' : 'lines'} above the detected header row.`
    );
  }

  const headers = matrix[headerIdx].map((h, idx) => h.trim() || `column_${idx + 1}`);
  const dataRows = matrix.slice(headerIdx + 1);
  const rawObjects = dataRows.map((cells) => {
    const obj: Record<string, unknown> = {};
    headers.forEach((header, idx) => {
      obj[header] = cells[idx] ?? '';
    });
    return obj;
  });

  return buildValidatedRecords(rawObjects, 'csv', headerIdx + 2, overrideMapping, extraWarnings);
}

export function buildManualRecord(
  input: ManualRecordInput
): { record: DailyRecord | null; error: string | null } {
  const isoDate = normalizeDateString(input.date);
  if (!isoDate) {
    return { record: null, error: 'Please enter a valid date (YYYY-MM-DD).' };
  }

  const demandVal = parseOptionalNumber(input.demandLiters);
  if (demandVal === null || demandVal === 'invalid' || demandVal < 0) {
    return { record: null, error: 'Demand must be a non-negative number in liters.' };
  }

  const tempVal = parseOptionalNumber(input.temperature);
  if (tempVal === 'invalid') {
    return { record: null, error: 'Temperature must be a valid number in °C.' };
  }

  const rainVal = parseOptionalNumber(input.rainfallMm);
  if (rainVal === 'invalid' || (rainVal !== null && rainVal < 0)) {
    return { record: null, error: 'Rainfall must be blank or a non-negative number in mm.' };
  }

  const { dayOfWeek, month } = deriveDateFields(isoDate);
  return {
    record: {
      date: isoDate,
      demandLiters: Math.round(demandVal),
      temperature: tempVal === null ? 25.0 : Math.round(tempVal * 10) / 10,
      rainfallMm: rainVal === null ? null : Math.round(rainVal * 10) / 10,
      isHoliday: input.isHoliday ? 1 : 0,
      dayOfWeek,
      month,
    },
    error: null,
  };
}

export function upsertRecord(records: DailyRecord[], incoming: DailyRecord): DailyRecord[] {
  const map = new Map<string, DailyRecord>();
  for (const r of records) {
    map.set(r.date, r);
  }
  map.set(incoming.date, incoming);
  return Array.from(map.values()).sort((a, b) => a.date.localeCompare(b.date));
}

export function createDatasetId(): string {
  return `ds_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

export function sanitizeFilename(name: string): string {
  const slug = name
    .toLowerCase()
    .trim()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
  return slug || 'custom_water_dataset';
}

export function loadCustomDatasets(): CustomDataset[] {
  if (typeof window === 'undefined' || !window.localStorage) return [];
  try {
    const raw = window.localStorage.getItem(CUSTOM_DATASETS_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter((item): item is CustomDataset => {
      if (!item || typeof item !== 'object') return false;
      const ds = item as Partial<CustomDataset>;
      return (
        typeof ds.id === 'string' &&
        typeof ds.name === 'string' &&
        Array.isArray(ds.records) &&
        ds.records.length > 0
      );
    });
  } catch {
    return [];
  }
}

export function saveCustomDatasets(
  datasets: CustomDataset[]
): { ok: boolean; error: string | null } {
  if (typeof window === 'undefined' || !window.localStorage) {
    return { ok: false, error: 'Browser storage is unavailable in this environment.' };
  }
  try {
    window.localStorage.setItem(CUSTOM_DATASETS_STORAGE_KEY, JSON.stringify(datasets));
    return { ok: true, error: null };
  } catch {
    return {
      ok: false,
      error: 'Unable to save dataset to browser storage (quota exceeded or blocked).',
    };
  }
}

export function triggerCsvDownload(csvContent: string, filename: string): void {
  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
