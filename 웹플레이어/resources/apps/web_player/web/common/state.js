const state = {
  submittingAnalysis: false,
  preferredModel: "",
  videos: [],
  models: [],
  jobs: [],
  selectedJobId: null,
  config: {},
  current: null,
  modelId: "",
  analysisMode: "verify",
  view: "original",
  uploading: false,
  polling: false,
  version: 0,
  hazardSelection: new Map(),
  deletingVideos: new Set(),
};

export { state };
