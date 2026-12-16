const { app, BrowserWindow, Menu } = require('electron');
const path = require('path');
const fs = require('fs');

// Disable standard menu bar
Menu.setApplicationMenu(null);

// Route all cache and user data into portable runtime directory
try {
  const portableUserData = path.resolve(__dirname, '..', '..', '..', 'runtime', 'desktop_profile');
  if (!fs.existsSync(portableUserData)) {
    fs.mkdirSync(portableUserData, { recursive: true });
  }
  app.setPath('userData', portableUserData);
} catch (e) {
  // Fall back to default if custom path fails
}

// Parse target URL from arguments or default
let targetUrl = 'http://127.0.0.1:5173/login';

for (let i = 1; i < process.argv.length; i++) {
  const arg = process.argv[i];
  if (arg.startsWith('http://') || arg.startsWith('https://')) {
    targetUrl = arg;
    break;
  } else if (arg.startsWith('--url=')) {
    targetUrl = arg.slice(6);
    break;
  }
}

let mainWindow = null;

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 1024,
    minHeight: 700,
    center: true,
    title: 'CyberGuard // Enterprise Security Operations',
    backgroundColor: '#040507',
    autoHideMenuBar: true,
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
      sandbox: true,
      devTools: false
    }
  });

  mainWindow.setMenu(null);

  mainWindow.loadURL(targetUrl);

  // Security: Prevent arbitrary navigation away from CyberGuard local server
  mainWindow.webContents.on('will-navigate', (event, url) => {
    try {
      const parsed = new URL(url);
      if (parsed.hostname !== '127.0.0.1' && parsed.hostname !== 'localhost') {
        event.preventDefault();
      }
    } catch {
      event.preventDefault();
    }
  });

  // Handle load failures gracefully with retry
  mainWindow.webContents.on('did-fail-load', (event, errorCode, errorDescription, validatedURL) => {
    if (errorCode !== -3) { // ERR_ABORTED is standard during redirects
      setTimeout(() => {
        if (mainWindow) {
          mainWindow.loadURL(targetUrl);
        }
      }, 1000);
    }
  });

  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

// Single instance lock
const gotTheLock = app.requestSingleInstanceLock();

if (!gotTheLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    }
  });

  app.whenReady().then(() => {
    createWindow();

    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) {
        createWindow();
      }
    });
  });
}

app.on('window-all-closed', () => {
  app.quit();
});
