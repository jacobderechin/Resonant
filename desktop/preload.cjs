const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("resonantDesktop", {
  startDrag(sampleId) {
    return ipcRenderer.invoke("resonant:start-drag", sampleId);
  },
});
