export const project = {
  name: "MetroPulse",
  group: "G242",
  problem: "MP197",
  modelName: "MP197MetroCrowdRegressor",
  championVersion: 8,
  experiment: "MP197_Metro_Crowd_Prediction",
  holdout: {
    records: 250,
    generated: 250,
    missing: 0,
    duplicates: 0,
    negativeFinal: 0,
  },
  drift: [
    { key: "ticket_price_rs", label: "Ticket price", psi: 3.337044, severity: "High" },
    { key: "temp_c", label: "Temperature", psi: 0.17502, severity: "Moderate" },
    { key: "nearby_offices", label: "Nearby offices", psi: 0.063628, severity: "Low" },
    { key: "feeder_buses", label: "Feeder buses", psi: 0.049824, severity: "Low" },
    { key: "rain_mm", label: "Rainfall", psi: 0.041949, severity: "Low" },
    { key: "hour", label: "Hour", psi: 0.039804, severity: "Low" },
  ],
  lineMae: [
    { line: "Red Line", mae: 340.612868, color: "#e77a79" },
    { line: "Blue Line", mae: 736.969056, color: "#6a9fd0" },
    { line: "Yellow Line", mae: 486.732799, color: "#d6b65f" },
  ],
  candidate: {
    championMae: 571.651017,
    candidateMae: 315.253813,
    improvement: 44.8520507,
    aliasChanged: false,
  },
  retraining: {
    originalTestMae: 179.650879,
    laterMae: 543.691383,
    decision: "RETRAINING_RECOMMENDED",
  },
};

export const predictionDefaults = {
  hour: 9,
  nearby_offices: 25,
  temp_c: 32,
  rain_mm: 5,
  feeder_buses: 12,
  ticket_price_rs: 30,
  day_type: "weekday",
  line: "Blue Line",
} as const;

export type PredictionInput = {
  hour: number;
  nearby_offices: number;
  temp_c: number;
  rain_mm: number;
  feeder_buses: number;
  ticket_price_rs: number;
  day_type: "weekday" | "weekend" | "holiday";
  line: "Blue Line" | "Red Line" | "Yellow Line";
};

export type PredictionResponse = {
  predicted_entries_per_hour: number;
};
