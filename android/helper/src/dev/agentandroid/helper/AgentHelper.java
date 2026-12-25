// Clean-room AGPL-3.0-only zero-APK app_process helper for agent-android.
// Runs under shell (UID 2000) via:
//   CLASSPATH=/data/local/tmp/agent-android-helper.dex app_process / dev.agentandroid.helper.AgentHelper ...
//
// Capabilities (zero APK install, zero Restricted Settings, zero FLAG_SECURE bypass):
//   1. Fast multi-window UiAutomation AX tree dump (waitForIdle=0, FLAG_DONT_SUPPRESS_ACCESSIBILITY_SERVICES,
//      API 34+ clearCache(), Compose testTag, mandatory password text redaction, bounded + crash-isolated walker).
//   2. Shell-context IClipboard get/set across Android 9-16 for IME-safe Korean/Unicode paste + restore.
//   3. AccessibilityNodeInfo.ACTION_SET_TEXT / SET_PROGRESS / IME_ENTER on editable fields (zero APK).
//   4. Native tap / drag / pinch / key injection with sync-mode checks and ACTION_CANCEL cleanup.
//   5. Headless VirtualDisplay lifecycle (create / capture / park / handoff / destroy).
//   6. (rev 7) Flutter / Jetpack Compose / WebView AX semantics (input_type, supports_set_text/paste,
//      framework tagging, index_path), `fast_mode` pipelined binary command channel on the
//      authenticated control socket, and IME-safe `ime_paste` with clipboard snapshot + restore.
//
// Socket contract: the server prints `READY <socketName> <token>` on stdout. Peers must be UID 0 or 2000.
// `auth <token>` (raw, not base64) is always accepted; `--require-auth` makes it mandatory before any command.

package dev.agentandroid.helper;

import android.accessibilityservice.AccessibilityServiceInfo;
import android.app.Notification;
import android.app.UiAutomation;
import android.content.AttributionSource;
import android.content.ClipData;
import android.content.Context;
import android.content.ContextWrapper;
import android.graphics.Bitmap;
import android.graphics.PixelFormat;
import android.graphics.Rect;
import android.hardware.display.DisplayManager;
import android.hardware.display.VirtualDisplay;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.Image;
import android.media.ImageReader;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.media.MediaRecorder;
import android.net.LocalServerSocket;
import android.net.LocalSocket;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.IBinder;
import android.os.Looper;
import android.os.ParcelFileDescriptor;
import android.os.SystemClock;
import android.system.ErrnoException;
import android.system.Os;
import android.system.OsConstants;
import android.system.StructPollfd;
import android.text.Spanned;
import android.text.style.ClickableSpan;
import android.util.Base64;
import android.util.Base64OutputStream;
import android.util.SparseArray;
import android.view.Display;
import android.view.InputDevice;
import android.view.InputEvent;
import android.view.KeyCharacterMap;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.Surface;
import android.view.accessibility.AccessibilityEvent;
import android.view.accessibility.AccessibilityNodeInfo;
import android.view.accessibility.AccessibilityWindowInfo;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.EOFException;
import java.io.FileDescriptor;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.net.SocketTimeoutException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.Callable;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.LockSupport;

public final class AgentHelper {
    private static final int HELPER_REV = 8;
    /** Version of the `fast_mode` length-prefixed binary framing (rev 7+). */
    private static final int FAST_VERSION = 1;
    /** Monotonic (elapsedRealtime) timestamp captured when this class is first loaded; fallback for process start. */
    private static final long CLASS_LOAD_MS = SystemClock.elapsedRealtime();
    private static volatile long initMs = -1L;
    private static volatile long uiAutomationMs = -1L;
    private static volatile long socketMs = -1L;
    private static volatile ServerWatchdog serverWatchdog;
    private static final int FLAG_DONT_SUPPRESS_ACCESSIBILITY_SERVICES = 1;
    private static final String SHELL_PACKAGE = "com.android.shell";
    private static final int SHELL_UID = 2000;
    private static final String COMPOSE_TEST_TAG_KEY = "androidx.compose.ui.semantics.testTag";
    private static final String ROLE_DESCRIPTION_KEY = "AccessibilityNodeInfo.roleDescription";
    private static final String CHROME_ROLE_KEY = "AccessibilityNodeInfo.chromeRole";
    private static final String TARGET_URL_KEY = "AccessibilityNodeInfo.targetUrl";
    private static final long TOAST_TTL_MS = 3500L;

    private static final int MAX_LINE_BYTES = 512 * 1024;
    private static final int SOCKET_READ_TIMEOUT_MS = 15_000;
    private static final long IDLE_MAX_MS = 10L * 60L * 1000L;
    private static final int MAX_CLIENTS = 8;
    private static final int MAX_EMERGENCY_RELEASE_CLIENTS = 2;

    private static final long AX_DEFAULT_TIMEOUT_MS = 8000L;
    private static final int AX_DEFAULT_MAX_NODES = 4096;
    private static final int AX_MAX_DEPTH = 60;
    /** Flutter / WebView / Compose virtual subtrees nest deeper than classic View hierarchies. */
    private static final int AX_MAX_DEPTH_EMBEDDED = 120;
    private static final int FW_WEBVIEW = 1;
    private static final int FW_FLUTTER = 2;
    private static final int FW_COMPOSE = 4;

    private static final int INJECT_ASYNC = 0;
    private static final int INJECT_WAIT_FOR_FINISH = 2;
    /** Hidden MotionEvent.FLAG_NO_FOCUS_CHANGE (AOSP input.h / MotionEvent.java): prevents secondary-display touches from stealing display 0 focus. */
    private static final int MOTION_EVENT_FLAG_NO_FOCUS_CHANGE = 0x40;

    private static final String XIAOMI_HINT =
            "Input injection was denied (INJECT_EVENTS). On Xiaomi/HyperOS/MIUI enable Developer options > "
                    + "'USB debugging (Security settings)' (requires a signed-in Mi account), then retry.";

    private static final class ToastRecord {
        final String text;
        final String pkg;
        final long expiresAtMs;
        ToastRecord(String text, String pkg, long expiresAtMs) {
            this.text = text;
            this.pkg = pkg;
            this.expiresAtMs = expiresAtMs;
        }
    }

    private static final class ScrollRecord {
        final int scrollX;
        final int scrollY;
        final int maxScrollX;
        final int maxScrollY;
        final int fromIndex;
        final int toIndex;
        final int itemCount;
        final String pkg;
        final long atMs;
        ScrollRecord(int scrollX, int scrollY, int maxScrollX, int maxScrollY,
                     int fromIndex, int toIndex, int itemCount, String pkg, long atMs) {
            this.scrollX = scrollX;
            this.scrollY = scrollY;
            this.maxScrollX = maxScrollX;
            this.maxScrollY = maxScrollY;
            this.fromIndex = fromIndex;
            this.toIndex = toIndex;
            this.itemCount = itemCount;
            this.pkg = pkg;
            this.atMs = atMs;
        }
    }

    private static final int MAX_VDISPLAY_CACHED_PNG_CHARS = 4 * 1024 * 1024;
    private static final int STREAM_SOCKET_TIMEOUT_MS = 5_000;

    private static final class VirtualDisplayEntry {
        final Object lock = new Object();
        final VirtualDisplay display;
        final int displayId;
        volatile ImageReader reader;
        volatile int width;
        volatile int height;
        volatile int dpi;
        volatile int appliedFlags;
        volatile String lastPngBase64;
        volatile long lastPngAtMs;
        VirtualDisplayEntry(VirtualDisplay display, ImageReader reader, int displayId,
                            int width, int height, int dpi, int appliedFlags) {
            this.display = display;
            this.reader = reader;
            this.displayId = displayId;
            this.width = width;
            this.height = height;
            this.dpi = dpi;
            this.appliedFlags = appliedFlags;
        }
        void clearCachedPng() {
            this.lastPngBase64 = null;
            this.lastPngAtMs = 0L;
        }
    }

    private static final class WinInfo {
        int windowId = -1;
        int layer = -1;
        int type = -1;
        int displayId = 0;
        boolean active;
        Rect bounds;
    }

    private static final class RootEntry {
        final AccessibilityNodeInfo root;
        final WinInfo win;
        RootEntry(AccessibilityNodeInfo root, WinInfo win) {
            this.root = root;
            this.win = win;
        }
    }

    private static final class RootSet {
        final List<RootEntry> entries = new ArrayList<>();
        boolean activeFound;
    }

    private static final class WalkCtx {
        final StringBuilder sb;
        final int maxNodes;
        int count;
        int errors;
        boolean truncated;
        final HashSet<AccessibilityNodeInfo> path = new HashSet<>();
        WinInfo win;
        Rect displayRect;
        WalkCtx(StringBuilder sb, int maxNodes) {
            this.sb = sb;
            this.maxNodes = maxNodes;
        }
    }

    private interface NodeFilter {
        boolean accept(AccessibilityNodeInfo node);
    }

    private static final class UiAutomationConflictException extends Exception {
        UiAutomationConflictException(String message) {
            super(message);
        }
    }

    private static final class LineTooLongException extends IOException {
        LineTooLongException() {
            super("line exceeds " + MAX_LINE_BYTES + " bytes");
        }
    }

    private static final class ReadTimeoutException extends IOException {
        final boolean midLine;
        ReadTimeoutException(boolean midLine) {
            super("read timeout");
            this.midLine = midLine;
        }
    }

    /** Capped, timeout-aware newline-delimited UTF-8 line reader. */
    private static final class LineReader {
        private final InputStream in;
        private final byte[] buf = new byte[8192];
        private int pos;
        private int lim;
        private final ByteArrayOutputStream acc = new ByteArrayOutputStream();

        LineReader(InputStream in) {
            this.in = in;
        }

        String readLine() throws IOException {
            while (true) {
                if (pos >= lim) {
                    int n;
                    try {
                        n = in.read(buf, 0, buf.length);
                    } catch (IOException e) {
                        if (isTimeout(e)) {
                            throw new ReadTimeoutException(acc.size() > 0);
                        }
                        throw e;
                    }
                    if (n < 0) {
                        if (acc.size() > 0) {
                            return takeLine();
                        }
                        return null;
                    }
                    pos = 0;
                    lim = n;
                }
                int start = pos;
                int nl = -1;
                for (int i = pos; i < lim; i++) {
                    if (buf[i] == '\n') {
                        nl = i;
                        break;
                    }
                }
                int end = nl >= 0 ? nl : lim;
                int chunk = end - start;
                if (acc.size() + chunk > MAX_LINE_BYTES) {
                    acc.reset();
                    throw new LineTooLongException();
                }
                acc.write(buf, start, chunk);
                pos = nl >= 0 ? nl + 1 : lim;
                if (nl >= 0) {
                    return takeLine();
                }
            }
        }

        /** Raw read that first drains bytes buffered past the last returned line (fast_mode switch). */
        int readRaw(byte[] dst, int off, int len) throws IOException {
            if (pos < lim) {
                int n = Math.min(len, lim - pos);
                System.arraycopy(buf, pos, dst, off, n);
                pos += n;
                return n;
            }
            return in.read(dst, off, len);
        }

        private String takeLine() {
            byte[] raw = acc.toByteArray();
            acc.reset();
            int len = raw.length;
            if (len > 0 && raw[len - 1] == '\r') {
                len--;
            }
            return new String(raw, 0, len, StandardCharsets.UTF_8);
        }

        private static boolean isTimeout(IOException e) {
            if (e instanceof SocketTimeoutException) {
                return true;
            }
            String m = String.valueOf(e.getMessage()).toLowerCase(Locale.ROOT);
            return m.contains("try again") || m.contains("timed out") || m.contains("eagain");
        }
    }

    // Shell-context wrappers (scrcpy-style FakeContext behaviour, hardened for Android 16/17).
    private static class ShellContext extends ContextWrapper {
        ShellContext(Context base) {
            super(base);
        }
        @Override
        public String getPackageName() {
            return SHELL_PACKAGE;
        }
        @Override
        public String getOpPackageName() {
            return SHELL_PACKAGE;
        }
        @Override
        public Context getApplicationContext() {
            return this;
        }
        @Override
        public int getDeviceId() {
            return 0;
        }
        @Override
        public Object getSystemService(String name) {
            Object svc = super.getSystemService(name);
            if (svc != null && (Context.CLIPBOARD_SERVICE.equals(name)
                    || "semclipboard".equals(name)
                    || Context.ACTIVITY_SERVICE.equals(name))) {
                patchServiceContext(svc, this);
            }
            return svc;
        }
        @Override
        public Context createWindowContext(int type, Bundle options) {
            try {
                return super.createWindowContext(type, options);
            } catch (RuntimeException ignored) {
                return this;
            }
        }
        @Override
        public Context createWindowContext(Display display, int type, Bundle options) {
            try {
                return super.createWindowContext(display, type, options);
            } catch (RuntimeException ignored) {
                return this;
            }
        }
        private static void patchServiceContext(Object svc, Context target) {
            Class<?> cls = svc.getClass();
            while (cls != null && cls != Object.class) {
                try {
                    Field f = cls.getDeclaredField("mContext");
                    f.setAccessible(true);
                    if (f.get(svc) != target) {
                        f.set(svc, target);
                    }
                    return;
                } catch (NoSuchFieldException ignored) {
                    cls = cls.getSuperclass();
                } catch (Throwable ignored) {
                    return;
                }
            }
        }
    }

    private static final class ShellContext31 extends ShellContext {
        ShellContext31(Context base) {
            super(base);
        }
        @Override
        public AttributionSource getAttributionSource() {
            return new AttributionSource.Builder(SHELL_UID).setPackageName(SHELL_PACKAGE).build();
        }
    }

    private static final class AxCacheEntry {
        final long treeSeq;
        final String prefixJson;
        final String suffixJson;
        AxCacheEntry(long treeSeq, String prefixJson, String suffixJson) {
            this.treeSeq = treeSeq;
            this.prefixJson = prefixJson;
            this.suffixJson = suffixJson;
        }
    }

    private static final int MAX_AX_CACHE_ENTRIES = 16;

    private HandlerThread handlerThread;
    private UiAutomation uiAutomation;
    private final AtomicBoolean axCacheDirty = new AtomicBoolean(true);
    private final AtomicLong axEventSeq = new AtomicLong(1L);
    private final AtomicLong axTreeSeq = new AtomicLong(1L);
    private final Map<String, AxCacheEntry> axCacheMap = new ConcurrentHashMap<>();
    private volatile boolean eventListenerActive = false;
    private final List<ToastRecord> recentToasts = new ArrayList<>();
    private volatile ScrollRecord lastScroll;
    private final Map<Integer, VirtualDisplayEntry> virtualDisplays = new ConcurrentHashMap<>();
    private final Object serviceInitLock = new Object();
    private volatile Context cachedShellContext;
    private Object clipboardService;
    private volatile Object semClipboardService;
    private volatile boolean semClipboardChecked;
    private Object inputManager;
    private Method injectInputEventMethod;
    private Method injectToTargetMethod;
    private volatile int targetUid = -1;
    private volatile Method setDisplayIdMethod;
    private volatile boolean setDisplayIdChecked;
    private volatile Object powerService;
    private volatile boolean powerChecked;
    private volatile Object displayManagerService;
    private volatile boolean displayManagerChecked;
    private final Map<Integer, Object[]> displayRectCache = new ConcurrentHashMap<>();

    private final Object commandLock = new Object();
    private final Map<String, FutureTask<String>> axInflight = new HashMap<>();
    private final AtomicInteger axConsecutiveTimeouts = new AtomicInteger(0);
    private final AtomicLong axSaturationSinceUptime = new AtomicLong(0L);
    private final ThreadPoolExecutor axExecutor = new ThreadPoolExecutor(
            2, 4, 30L, TimeUnit.SECONDS, new ArrayBlockingQueue<Runnable>(4), new ThreadFactory() {
                private final AtomicInteger n = new AtomicInteger();
                @Override
                public Thread newThread(Runnable r) {
                    Thread t = new Thread(r, "agent-android-ax-exec-" + n.incrementAndGet());
                    t.setDaemon(true);
                    return t;
                }
            });

    private boolean requireAuth;
    private String authToken;
    private volatile byte[] authSecretBytes;
    private volatile String controlSocketName;
    private final AtomicBoolean quitRequested = new AtomicBoolean(false);
    private volatile LocalServerSocket activeServer;
    private volatile VideoSession activeVideoSession;
    private volatile AudioSession activeAudioSession;
    private volatile InputFastSession activeInputFastSession;
    private final UhidManager uhidManager = new UhidManager();
    private final Set<PointersState> activePointerStates = new HashSet<>();
    private final AtomicLong releaseEpoch = new AtomicLong(0L);

    public static void main(String[] args) {
        // P0-AH-06: under `adb root` the helper starts as UID 0; IClipboard & friends need the shell identity.
        try {
            if (Os.getuid() == 0) {
                try {
                    Os.setgid(SHELL_UID);
                } catch (Throwable ignored) {
                }
                Os.setuid(SHELL_UID);
            }
        } catch (Throwable ignored) {
        }
        if (Looper.getMainLooper() == null) {
            Looper.prepareMainLooper();
        }
        initMs = Math.max(0L, SystemClock.elapsedRealtime() - processStartElapsed());
        final AgentHelper helper = new AgentHelper();
        // Eagerly create and cache ShellContext on the main Looper thread so worker threads
        // (vdisplay_create, video_stream_start, API 31+ audio_stream_start) never invoke
        // ActivityThread.systemMain() on a non-Looper thread.
        try {
            helper.createShellContext();
        } catch (Throwable ignored) {
        }
        try {
            String socketName = null;
            String onceCmd = null;
            String onceB64 = null;
            boolean watchdog = false;
            boolean selfWatchdog = true;
            for (int i = 0; i < args.length; i++) {
                String a = args[i];
                if ("--socket".equals(a) && i + 1 < args.length) {
                    socketName = args[++i];
                } else if ("--once".equals(a) && i + 1 < args.length) {
                    onceCmd = args[++i];
                    if (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                        onceB64 = args[++i];
                    }
                } else if ("--require-auth".equals(a)) {
                    helper.requireAuth = true;
                } else if ("--watchdog".equals(a)) {
                    watchdog = true;
                } else if ("--self-watchdog".equals(a)) {
                    selfWatchdog = true;
                } else if ("--no-self-watchdog".equals(a)) {
                    selfWatchdog = false;
                }
            }
            if (watchdog) {
                helper.startWatchdog();
            }
            if (socketName != null) {
                if (selfWatchdog) {
                    ServerWatchdog w = new ServerWatchdog(helper);
                    serverWatchdog = w;
                    w.start();
                }
                helper.serveSocket(socketName);
            } else if (onceCmd != null) {
                String payload = onceB64 != null ? decodeB64(onceB64) : "";
                String resp = helper.handleCommand(onceCmd, payload);
                System.out.println(resp);
            } else {
                System.out.println("{\"ok\":false,\"error\":\"INVALID_ARGS\",\"message\":\"Use --socket <name> [--require-auth] [--watchdog] [--no-self-watchdog] or --once <cmd> [b64]\"}");
                System.exit(2);
            }
        } catch (Throwable t) {
            System.out.println(errJson("HELPER_ERROR", String.valueOf(t)));
            System.exit(1);
        } finally {
            helper.shutdown();
        }
    }

    private static long processStartElapsed() {
        try {
            long v = android.os.Process.getStartElapsedRealtime();
            if (v > 0 && v <= CLASS_LOAD_MS) {
                return v;
            }
        } catch (Throwable ignored) {
        }
        return CLASS_LOAD_MS;
    }

    /**
     * Two-tier self-healing watchdog. Tier (a): a dedicated HandlerThread must acknowledge a tiny heartbeat
     * runnable posted every TICK_MS; if one stays unacknowledged for HANG_MS of awake time (or if `axExecutor`
     * remains saturated/wedged past AX_SATURATION_HANG_MS) the process exits 12.
     * Tier (b): core system binders (activity/package/window/accessibility) are pinged every BINDER_MS;
     * BINDER_FAIL_LIMIT consecutive failed rounds exit 13. The host daemon observes the exit code and restarts.
     */
    static final class ServerWatchdog extends Thread {
        static final long TICK_MS = 5_000L;
        static final long HANG_MS = 60_000L;
        static final long AX_SATURATION_HANG_MS = 30_000L;
        static final long BINDER_MS = 15_000L;
        static final int BINDER_FAIL_LIMIT = 3;
        static final int EXIT_HANG = 12;
        static final int EXIT_BINDER = 13;
        private static final String[] SERVICES = {"activity", "package", "window", "accessibility"};

        private final AgentHelper owner;
        private final AtomicLong beats = new AtomicLong();
        private final AtomicBoolean pending = new AtomicBoolean(false);
        private volatile long pendingSinceUptime;
        private HandlerThread beatThread;
        private Handler beatHandler;
        private Method getService;

        ServerWatchdog(AgentHelper owner) {
            super("agent-android-self-watchdog");
            this.owner = owner;
            setDaemon(true);
        }

        long beats() {
            return beats.get();
        }

        @Override
        public void run() {
            try {
                beatThread = new HandlerThread("agent-android-heartbeat");
                beatThread.setDaemon(true);
                beatThread.start();
                beatHandler = new Handler(beatThread.getLooper());
            } catch (Throwable t) {
                System.err.println("agent-android self-watchdog: heartbeat thread unavailable: " + t);
                return;
            }
            try {
                Class<?> sm = Class.forName("android.os.ServiceManager");
                getService = sm.getDeclaredMethod("getService", String.class);
                getService.setAccessible(true);
            } catch (Throwable t) {
                getService = null;
            }
            final Runnable beat = new Runnable() {
                @Override
                public void run() {
                    beats.incrementAndGet();
                    pending.set(false);
                }
            };
            long lastBinder = SystemClock.uptimeMillis();
            int binderFails = 0;
            while (true) {
                long now = SystemClock.uptimeMillis();
                if (pending.get()) {
                    if (now - pendingSinceUptime >= HANG_MS) {
                        die("heartbeat unacknowledged for " + (now - pendingSinceUptime) + "ms", EXIT_HANG);
                    }
                } else {
                    pendingSinceUptime = now;
                    pending.set(true);
                    if (!beatHandler.post(beat)) {
                        pending.set(false);
                    }
                }
                if (owner != null && owner.isAxExecutorWedged(now, AX_SATURATION_HANG_MS)) {
                    die("axExecutor saturated/wedged (active=" + owner.axExecutor.getActiveCount()
                            + ", consecutive_timeouts=" + owner.axConsecutiveTimeouts.get() + ")", EXIT_HANG);
                }
                if (getService != null && now - lastBinder >= BINDER_MS) {
                    lastBinder = now;
                    if (pingServices()) {
                        binderFails = 0;
                    } else if (++binderFails >= BINDER_FAIL_LIMIT) {
                        die("system binders unresponsive for " + binderFails + " consecutive rounds", EXIT_BINDER);
                    }
                }
                try {
                    Thread.sleep(TICK_MS);
                } catch (InterruptedException e) {
                    return;
                }
            }
        }

        private boolean pingServices() {
            for (String name : SERVICES) {
                try {
                    Object b = getService.invoke(null, name);
                    if (!(b instanceof IBinder) || !((IBinder) b).pingBinder()) {
                        return false;
                    }
                } catch (Throwable t) {
                    return false;
                }
            }
            return true;
        }

        private static void die(String reason, final int code) {
            System.err.println("agent-android self-watchdog: " + reason + "; exiting " + code);
            System.err.flush();
            Thread halter = new Thread(() -> {
                try {
                    Thread.sleep(2000);
                } catch (InterruptedException ignored) {
                }
                Runtime.getRuntime().halt(code);
            }, "agent-android-self-watchdog-halt");
            halter.setDaemon(true);
            halter.start();
            System.exit(code);
        }
    }

    /** P1-AH-10: detach into own session and exit (restoring state) once stdin reaches EOF (USB unplug). */
    private void startWatchdog() {
        try {
            Os.setsid();
        } catch (Throwable ignored) {
        }
        Thread t = new Thread(() -> {
            try {
                InputStream in = System.in;
                byte[] sink = new byte[256];
                while (in.read(sink) >= 0) {
                    // drain
                }
            } catch (Throwable ignored) {
            }
            Thread killer = new Thread(() -> {
                try {
                    Thread.sleep(3000);
                } catch (InterruptedException ignored) {
                }
                Runtime.getRuntime().halt(0);
            }, "agent-android-watchdog-halt");
            killer.setDaemon(true);
            killer.start();
            try {
                shutdown();
            } catch (Throwable ignored) {
            }
            Runtime.getRuntime().halt(0);
        }, "agent-android-watchdog");
        t.setDaemon(true);
        t.start();
    }

    private static String bytesToHex(byte[] raw) {
        StringBuilder sb = new StringBuilder(raw.length * 2);
        for (byte b : raw) {
            sb.append(Character.forDigit((b >> 4) & 0xF, 16)).append(Character.forDigit(b & 0xF, 16));
        }
        return sb.toString();
    }

    private void serveSocket(String socketName) throws Exception {
        byte[] secret = new byte[32];
        new SecureRandom().nextBytes(secret);
        authSecretBytes = secret;
        authToken = bytesToHex(secret);
        controlSocketName = socketName;
        long socketT0 = SystemClock.elapsedRealtime();
        final LocalServerSocket server = new LocalServerSocket(socketName);
        socketMs = SystemClock.elapsedRealtime() - socketT0;
        activeServer = server;
        System.out.println("READY " + socketName + " " + authToken);
        System.out.flush();
        final AtomicInteger active = new AtomicInteger();
        try {
            while (!quitRequested.get()) {
                final LocalSocket client;
                try {
                    client = server.accept();
                } catch (IOException e) {
                    if (quitRequested.get()) {
                        break;
                    }
                    throw e;
                }
                final int curClients = active.get();
                if (curClients >= MAX_CLIENTS + MAX_EMERGENCY_RELEASE_CLIENTS) {
                    closeQuietly(client);
                    continue;
                }
                final boolean emergencyReleaseOnly = curClients >= MAX_CLIENTS;
                active.incrementAndGet();
                Thread t = new Thread(() -> {
                    try {
                        if (handleClient(client, emergencyReleaseOnly)) {
                            quitRequested.set(true);
                            LocalServerSocket s = activeServer;
                            if (s != null) {
                                try {
                                    s.close();
                                } catch (Throwable ignored) {
                                }
                            }
                        }
                    } finally {
                        closeQuietly(client);
                        active.decrementAndGet();
                    }
                }, "agent-android-client");
                t.setDaemon(true);
                t.start();
            }
        } finally {
            try {
                server.close();
            } catch (Throwable ignored) {
            }
        }
    }

    private static void closeQuietly(LocalSocket s) {
        try {
            s.close();
        } catch (Throwable ignored) {
        }
    }

    private boolean tokenMatches(String presented) {
        if (authToken == null || presented == null) {
            return false;
        }
        byte[] expected = authToken.getBytes(StandardCharsets.UTF_8);
        String p = presented.trim();
        if (MessageDigest.isEqual(p.getBytes(StandardCharsets.UTF_8), expected)) {
            return true;
        }
        try {
            return MessageDigest.isEqual(Base64.decode(p, Base64.DEFAULT), expected);
        } catch (Throwable ignored) {
            return false;
        }
    }

    /** @return true only when the peer explicitly sent `quit`. EOF / errors / auth failures return false. */
    private boolean handleClient(LocalSocket client, boolean emergencyReleaseOnly) {
        try {
            int uid = client.getPeerCredentials().getUid();
            if (uid != 0 && uid != SHELL_UID) {
                return false;
            }
            client.setSoTimeout(SOCKET_READ_TIMEOUT_MS);
            LineReader reader = new LineReader(client.getInputStream());
            OutputStream out = client.getOutputStream();
            boolean authed = !requireAuth;
            boolean sawCommand = false;
            long lastActivity = SystemClock.uptimeMillis();
            while (true) {
                String line;
                try {
                    line = reader.readLine();
                } catch (ReadTimeoutException rt) {
                    if (rt.midLine || !sawCommand || SystemClock.uptimeMillis() - lastActivity > IDLE_MAX_MS) {
                        return false;
                    }
                    continue;
                } catch (LineTooLongException tooLong) {
                    writeLine(out, errJson("LINE_TOO_LONG", "Command line exceeds " + MAX_LINE_BYTES + " bytes."));
                    return false;
                }
                if (line == null) {
                    return false;
                }
                String trimmed = line.trim();
                if (trimmed.isEmpty()) {
                    continue;
                }
                sawCommand = true;
                lastActivity = SystemClock.uptimeMillis();
                String cmd;
                String rest = "";
                int space = trimmed.indexOf(' ');
                if (space == -1) {
                    cmd = trimmed;
                } else {
                    cmd = trimmed.substring(0, space);
                    rest = trimmed.substring(space + 1).trim();
                }
                if ("auth".equals(cmd)) {
                    if (tokenMatches(rest)) {
                        authed = true;
                        writeLine(out, "{\"ok\":true,\"authenticated\":true}");
                        continue;
                    }
                    writeLine(out, errJson("AUTH_FAILED", "Invalid helper auth token."));
                    return false;
                }
                if (!authed) {
                    writeLine(out, errJson("AUTH_REQUIRED", "Send `auth <token>` (from the READY line) first."));
                    return false;
                }
                if ("quit".equals(cmd)) {
                    writeLine(out, "{\"ok\":true,\"quit\":true}");
                    return true;
                }
                if ("release_all".equals(cmd)) {
                    writeLine(out, releaseAllJson());
                    lastActivity = SystemClock.uptimeMillis();
                    continue;
                }
                if (emergencyReleaseOnly) {
                    writeLine(out, errJson("HELPER_BUSY", "Client slots saturated; only release_all is permitted."));
                    continue;
                }
                if ("ax_seq".equals(cmd)) {
                    // Read-only atomic/volatile probe: bypass commandLock so long dumps/drags never stall polling.
                    writeLine(out, axSeqJson());
                    lastActivity = SystemClock.uptimeMillis();
                    continue;
                }
                if ("fast_mode".equals(cmd)) {
                    writeLine(out, "{\"ok\":true,\"fast_mode\":true,\"fast_version\":" + FAST_VERSION
                            + ",\"helper_rev\":" + HELPER_REV + ",\"max_frame\":" + FAST_MAX_FRAME + "}");
                    serveFastMode(reader, out);
                    return false;
                }
                String payload;
                try {
                    payload = decodeB64(rest);
                } catch (Throwable t) {
                    writeLine(out, errJson("INVALID_ARGS", "Payload is not valid base64."));
                    continue;
                }
                String resp;
                synchronized (commandLock) {
                    resp = handleCommand(cmd, payload);
                }
                writeLine(out, resp);
                lastActivity = SystemClock.uptimeMillis();
            }
        } catch (Throwable ignored) {
        }
        return false;
    }

    private static void writeLine(OutputStream out, String s) throws IOException {
        out.write((s + "\n").getBytes(StandardCharsets.UTF_8));
        out.flush();
    }

    private String handleCommand(String cmd, String payload) {
        try {
            switch (cmd) {
                case "ping":
                    return "{\"ok\":true,\"api\":" + Build.VERSION.SDK_INT + ",\"vdisplay\":" + (Build.VERSION.SDK_INT >= 29)
                            + ",\"multitouch\":true,\"inject_tap\":true,\"toasts\":true,\"helper_rev\":" + HELPER_REV
                            + ",\"auth\":true,\"auth_required\":" + requireAuth
                            + ",\"set_progress\":true,\"set_text_at\":true,\"ime_enter\":" + (Build.VERSION.SDK_INT >= 30)
                            + ",\"display_info\":true,\"vdisplay_park\":" + (Build.VERSION.SDK_INT >= 29)
                            + ",\"vdisplay_resize\":" + (Build.VERSION.SDK_INT >= 29)
                            + ",\"set_display_power\":true,\"keep_active\":true"
                            + ",\"uhid_available\":" + probeUhidAvailable()
                            + ",\"audio_capture_supported\":" + (Build.VERSION.SDK_INT >= 30)
                            + ",\"video_channel_supported\":true"
                            + ",\"touch_plan\":true,\"input_fast\":true"
                            + ",\"helper_protocol\":" + HELPER_REV + ",\"fast_batch\":true,\"fast_version\":" + FAST_VERSION
                            + ",\"ime_paste\":true,\"ax_v7\":true,\"window_state\":true"
                            + ",\"watchdog_active\":" + (serverWatchdog != null && serverWatchdog.isAlive())
                            + ",\"watchdog_beats\":" + (serverWatchdog != null ? serverWatchdog.beats() : 0L)
                            + ",\"timings\":{\"init_ms\":" + initMs + ",\"uiautomation_ms\":" + uiAutomationMs
                            + ",\"socket_ms\":" + socketMs + "}}";
                case "set_display_power":
                    return setDisplayPowerJson(payload);
                case "keep_active":
                    return keepActiveJson(payload);
                case "dump":
                case "dump_ax":
                    return dumpAccessibilityTree(payload);
                case "ax_seq":
                    return axSeqJson();
                case "get_clipboard":
                    return getClipboardJson();
                case "set_clipboard":
                    return setClipboardJson(payload);
                case "set_text":
                    return setTextLegacyJson(payload);
                case "set_text_at":
                case "set_text_ex":
                    return setTextJsonCommand(payload, "set_text_at".equals(cmd));
                case "ime_paste":
                    return imePasteJson(payload);
                case "ime_enter":
                    return imeEnterJson(payload);
                case "set_progress":
                    return setProgressJson(payload);
                case "inject_key":
                    return injectKeyJson(payload);
                case "inject_tap":
                    return injectTapJson(payload);
                case "inject_drag":
                    return injectDragJson(payload);
                case "inject_pinch":
                    return injectPinchJson(payload);
                case "set_target_uid":
                    return setTargetUidJson(payload);
                case "display_info":
                    return displayInfoJson(payload);
                case "window_state":
                    return windowStateJson(payload);
                case "vdisplay_create":
                    return vdisplayCreateJson(payload);
                case "vdisplay_resize":
                    return vdisplayResizeJson(payload);
                case "vdisplay_capture":
                    return vdisplayCaptureJson(payload);
                case "vdisplay_handoff":
                    return vdisplayHandoffJson(payload);
                case "vdisplay_park":
                    return vdisplayParkJson(payload);
                case "vdisplay_destroy":
                    return vdisplayDestroyJson(payload);
                case "vdisplay_list":
                    return vdisplayListJson();
                case "video_stream_start":
                case "video_start":
                    return videoStreamStartJson(payload);
                case "video_stream_stop":
                case "video_stop":
                    return videoStreamStopJson();
                case "video_request_sync":
                case "video_sync":
                    return videoRequestSyncJson();
                case "audio_stream_start":
                case "audio_start":
                    return audioStreamStartJson(payload);
                case "audio_stream_stop":
                case "audio_stop":
                    return audioStreamStopJson();
                case "inject_touch_plan":
                case "touch_plan":
                    return injectTouchPlanJson(payload);
                case "input_fast_start":
                    return inputFastStartJson();
                case "input_fast_stop":
                    return inputFastStopJson();
                case "uhid_create":
                    return uhidCreateJson(payload);
                case "uhid_input":
                    return uhidInputJson(payload);
                case "uhid_destroy":
                    return uhidDestroyJson(payload);
                case "release_all":
                    return releaseAllJson();
                default:
                    return errJson("UNKNOWN_CMD", "Unknown helper command: " + cmd);
            }
        } catch (UiAutomationConflictException ce) {
            return errJson("UIAUTOMATION_CONFLICT", ce.getMessage());
        } catch (Throwable t) {
            Throwable root = unwrap(t);
            if (root instanceof SecurityException && String.valueOf(root.getMessage()).contains("INJECT_EVENTS")) {
                return errJson("INJECT_EVENTS_DENIED", XIAOMI_HINT);
            }
            if (root instanceof UiAutomationConflictException) {
                return errJson("UIAUTOMATION_CONFLICT", root.getMessage());
            }
            return errJson("COMMAND_FAILED", root.getClass().getSimpleName() + ": " + root.getMessage());
        }
    }

    private static Throwable unwrap(Throwable t) {
        Throwable cur = t;
        for (int i = 0; i < 8 && cur != null; i++) {
            if ((cur instanceof InvocationTargetException || cur instanceof ExecutionException)
                    && cur.getCause() != null) {
                cur = cur.getCause();
            } else {
                break;
            }
        }
        return cur != null ? cur : t;
    }

    // ------------------------------------------------------------------
    // Bounded AX execution (P0-AH-01 wedge isolation) + dead-connection recovery (P1-AH-01)
    // ------------------------------------------------------------------

    private boolean isDeadUiAutomation(Throwable t) {
        Throwable cur = t;
        for (int i = 0; i < 8 && cur != null; i++) {
            if (cur instanceof android.os.DeadObjectException) {
                return true;
            }
            String m = cur.getMessage();
            if (m != null && m.toLowerCase(Locale.ROOT).contains("not connected")) {
                return true;
            }
            cur = cur.getCause();
        }
        return false;
    }

    private String runWithReconnect(Callable<String> work) throws Exception {
        try {
            return work.call();
        } catch (Exception first) {
            if (!isDeadUiAutomation(first) || unwrap(first) instanceof UiAutomationConflictException) {
                throw first;
            }
            resetUiAutomation();
            return work.call();
        }
    }

    private boolean isAxExecutorWedged(long nowUptimeMs, long maxSaturationMs) {
        int active = axExecutor.getActiveCount();
        int maxPool = axExecutor.getMaximumPoolSize();
        boolean saturated = active >= maxPool || (active >= 2 && axConsecutiveTimeouts.get() >= 3);
        if (!saturated) {
            axSaturationSinceUptime.set(0L);
            return false;
        }
        long since = axSaturationSinceUptime.get();
        if (since == 0L) {
            axSaturationSinceUptime.compareAndSet(0L, nowUptimeMs);
            return false;
        }
        return (nowUptimeMs - since) >= maxSaturationMs;
    }

    private void recordAxSuccess() {
        axConsecutiveTimeouts.set(0);
        axSaturationSinceUptime.set(0L);
    }

    private void recordAxTimeoutOrBusy() {
        axConsecutiveTimeouts.incrementAndGet();
        axSaturationSinceUptime.compareAndSet(0L, SystemClock.uptimeMillis());
    }

    private String awaitAx(FutureTask<String> task, long timeoutMs, String what) throws Exception {
        try {
            String res = task.get(timeoutMs, TimeUnit.MILLISECONDS);
            recordAxSuccess();
            return res;
        } catch (TimeoutException te) {
            task.cancel(true);
            axExecutor.purge();
            recordAxTimeoutOrBusy();
            return errJson("AX_TIMEOUT", what + " did not finish within " + timeoutMs
                    + "ms (AccessibilityManager Binder may be wedged).");
        } catch (ExecutionException ee) {
            Throwable c = ee.getCause();
            if (c instanceof Exception) {
                throw (Exception) c;
            }
            throw new RuntimeException(c);
        }
    }

    /** Single-flight per key: concurrent callers join the same in-flight FutureTask. */
    private String runAxSingleFlight(final String key, long timeoutMs, final Callable<String> work) throws Exception {
        final FutureTask<String>[] holder = new FutureTask[1];
        boolean owner = false;
        synchronized (axInflight) {
            holder[0] = axInflight.get(key);
            if (holder[0] == null) {
                holder[0] = new FutureTask<>(() -> {
                    try {
                        return runWithReconnect(work);
                    } finally {
                        synchronized (axInflight) {
                            if (axInflight.get(key) == holder[0]) {
                                axInflight.remove(key);
                            }
                        }
                    }
                });
                axInflight.put(key, holder[0]);
                owner = true;
            }
        }
        FutureTask<String> task = holder[0];
        if (owner) {
            try {
                axExecutor.execute(task);
            } catch (RejectedExecutionException rej) {
                synchronized (axInflight) {
                    if (axInflight.get(key) == task) {
                        axInflight.remove(key);
                    }
                }
                task.cancel(true);
                axExecutor.purge();
                recordAxTimeoutOrBusy();
                return errJson("AX_BUSY", "Accessibility worker pool is saturated by wedged requests.");
            }
        }
        try {
            String res = task.get(timeoutMs, TimeUnit.MILLISECONDS);
            recordAxSuccess();
            return res;
        } catch (TimeoutException te) {
            synchronized (axInflight) {
                if (axInflight.get(key) == task) {
                    axInflight.remove(key);
                }
            }
            task.cancel(true);
            axExecutor.purge();
            recordAxTimeoutOrBusy();
            return errJson("AX_TIMEOUT", key + " did not finish within " + timeoutMs
                    + "ms (AccessibilityManager Binder may be wedged).");
        } catch (ExecutionException ee) {
            Throwable c = ee.getCause();
            if (c instanceof Exception) {
                throw (Exception) c;
            }
            throw new RuntimeException(c);
        }
    }

    private String runAxBounded(long timeoutMs, final Callable<String> work, String what) throws Exception {
        FutureTask<String> task = new FutureTask<>(() -> runWithReconnect(work));
        try {
            axExecutor.execute(task);
        } catch (RejectedExecutionException rej) {
            task.cancel(true);
            axExecutor.purge();
            recordAxTimeoutOrBusy();
            return errJson("AX_BUSY", "Accessibility worker pool is saturated by wedged requests.");
        }
        return awaitAx(task, timeoutMs, what);
    }

    // ------------------------------------------------------------------
    // UiAutomation lifecycle (zero waitForIdle, TalkBack-safe)
    // ------------------------------------------------------------------

    private static void disconnectUiAutomationQuietly(UiAutomation ua) {
        if (ua == null) {
            return;
        }
        try {
            Method disconnect = UiAutomation.class.getDeclaredMethod("disconnect");
            disconnect.setAccessible(true);
            disconnect.invoke(ua);
        } catch (Throwable ignored) {
        }
    }

    private synchronized void resetUiAutomation() {
        if (uiAutomation != null) {
            disconnectUiAutomationQuietly(uiAutomation);
            uiAutomation = null;
        }
        if (handlerThread != null) {
            try {
                handlerThread.quitSafely();
            } catch (Throwable ignored) {
            }
            handlerThread = null;
        }
        eventListenerActive = false;
        axCacheDirty.set(true);
        axCacheMap.clear();
        axTreeSeq.incrementAndGet();
        axEventSeq.incrementAndGet();
    }

    private synchronized UiAutomation ensureUiAutomation() throws Exception {
        if (uiAutomation != null) {
            return uiAutomation;
        }
        handlerThread = new HandlerThread("agent-android-ax");
        handlerThread.start();
        Looper looper = handlerThread.getLooper();

        Class<?> connCls = Class.forName("android.app.UiAutomationConnection");
        Object conn = connCls.getDeclaredConstructor().newInstance();
        Class<?> iConnCls = Class.forName("android.app.IUiAutomationConnection");
        Constructor<UiAutomation> ctor = UiAutomation.class.getDeclaredConstructor(Looper.class, iConnCls);
        ctor.setAccessible(true);
        UiAutomation ua = ctor.newInstance(looper, conn);

        final long connectT0 = SystemClock.elapsedRealtime();
        final Throwable[] connectErr = new Throwable[1];
        final Object connectLock = new Object();
        final boolean[] connectAbandoned = new boolean[1];
        final boolean[] connectSucceeded = new boolean[1];
        Thread connectThread = new Thread(() -> {
            boolean connected = false;
            try {
                Method connectFlags = UiAutomation.class.getDeclaredMethod("connect", int.class);
                connectFlags.setAccessible(true);
                connectFlags.invoke(ua, FLAG_DONT_SUPPRESS_ACCESSIBILITY_SERVICES);
                connected = true;
            } catch (Throwable t) {
                Throwable cause = t.getCause() != null ? t.getCause() : t;
                String msg = String.valueOf(cause.getMessage());
                if (cause instanceof IllegalStateException
                        || msg.toLowerCase().contains("already registered")
                        || msg.toLowerCase().contains("uiautomation")) {
                    connectErr[0] = cause;
                    return;
                }
            }
            if (!connected) {
                try {
                    Method connectNoArg = UiAutomation.class.getDeclaredMethod("connect");
                    connectNoArg.setAccessible(true);
                    connectNoArg.invoke(ua);
                    connected = true;
                } catch (Throwable t) {
                    connectErr[0] = t.getCause() != null ? t.getCause() : t;
                }
            }
            if (connected) {
                boolean shouldDisconnect;
                synchronized (connectLock) {
                    connectSucceeded[0] = true;
                    shouldDisconnect = connectAbandoned[0];
                }
                if (shouldDisconnect) {
                    disconnectUiAutomationQuietly(ua);
                }
            }
        }, "agent-android-ax-connect");
        connectThread.setDaemon(true);
        connectThread.start();
        connectThread.join(2500);
        if (connectThread.isAlive()) {
            boolean alreadyConnected;
            synchronized (connectLock) {
                connectAbandoned[0] = true;
                alreadyConnected = connectSucceeded[0];
            }
            if (alreadyConnected) {
                disconnectUiAutomationQuietly(ua);
            }
            handlerThread.quitSafely();
            handlerThread = null;
            throw new UiAutomationConflictException(
                    "UiAutomation.connect() timed out after 2500ms; another UiAutomation client is likely already registered on this device.");
        }
        if (connectErr[0] != null) {
            handlerThread.quitSafely();
            handlerThread = null;
            String msg = String.valueOf(connectErr[0].getMessage());
            if (connectErr[0] instanceof IllegalStateException
                    || msg.toLowerCase().contains("already registered")
                    || msg.toLowerCase().contains("uiautomation")) {
                throw new UiAutomationConflictException(
                        "Another UiAutomation client is already registered on this device: " + msg);
            }
            if (connectErr[0] instanceof Exception) {
                throw (Exception) connectErr[0];
            }
            throw new RuntimeException(connectErr[0]);
        }

        try {
            AccessibilityServiceInfo info = ua.getServiceInfo();
            if (info != null) {
                info.flags |= AccessibilityServiceInfo.FLAG_REPORT_VIEW_IDS
                        | AccessibilityServiceInfo.FLAG_RETRIEVE_INTERACTIVE_WINDOWS
                        | AccessibilityServiceInfo.FLAG_INCLUDE_NOT_IMPORTANT_VIEWS;
                ua.setServiceInfo(info);
            }
        } catch (Throwable ignored) {
        }

        // Register event listener for event-driven AX cache invalidation + Toast / scroll capture.
        try {
            ua.setOnAccessibilityEventListener(event -> {
                if (event == null) {
                    return;
                }
                int et = event.getEventType();
                if (et == AccessibilityEvent.TYPE_WINDOW_CONTENT_CHANGED
                        || et == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED
                        || et == AccessibilityEvent.TYPE_WINDOWS_CHANGED
                        || et == AccessibilityEvent.TYPE_VIEW_SCROLLED
                        || et == AccessibilityEvent.TYPE_VIEW_TEXT_CHANGED
                        || et == AccessibilityEvent.TYPE_VIEW_SELECTED
                        || et == AccessibilityEvent.TYPE_VIEW_FOCUSED
                        || et == AccessibilityEvent.TYPE_VIEW_CLICKED) {
                    axTreeSeq.incrementAndGet();
                    axEventSeq.incrementAndGet();
                    axCacheDirty.set(true);
                }
                if (et == AccessibilityEvent.TYPE_VIEW_SCROLLED) {
                    // P2-AH-03: remember the latest scroll position for `inject_drag` responses.
                    lastScroll = new ScrollRecord(
                            event.getScrollX(), event.getScrollY(),
                            event.getMaxScrollX(), event.getMaxScrollY(),
                            event.getFromIndex(), event.getToIndex(), event.getItemCount(),
                            charSeqStr(event.getPackageName()), SystemClock.uptimeMillis());
                }
                if (et == AccessibilityEvent.TYPE_NOTIFICATION_STATE_CHANGED) {
                    // P1-AH-04: Android 11+/OEM toasts are not always class-named "toast"; anything that is
                    // not a status-bar Notification payload is treated as a toast.
                    CharSequence cls = event.getClassName();
                    boolean named = cls != null && cls.toString().toLowerCase(Locale.ROOT).contains("toast");
                    boolean notStatusBar = !(event.getParcelableData() instanceof Notification);
                    if (named || notStatusBar) {
                        StringBuilder tsb = new StringBuilder();
                        List<CharSequence> texts = event.getText();
                        if (texts != null) {
                            for (CharSequence c : texts) {
                                if (c != null && c.length() > 0) {
                                    if (tsb.length() > 0) {
                                        tsb.append(' ');
                                    }
                                    tsb.append(c);
                                }
                            }
                        }
                        if (tsb.length() > 0) {
                            String tpkg = charSeqStr(event.getPackageName());
                            long exp = SystemClock.uptimeMillis() + TOAST_TTL_MS;
                            synchronized (recentToasts) {
                                recentToasts.add(new ToastRecord(tsb.toString(), tpkg, exp));
                                if (recentToasts.size() > 16) {
                                    recentToasts.remove(0);
                                }
                            }
                            // Notify ax_seq pollers that a live toast arrived without invalidating the AX node tree cache.
                            axEventSeq.incrementAndGet();
                        }
                    }
                }
            });
            eventListenerActive = true;
        } catch (Throwable ignored) {
            eventListenerActive = false;
        }

        uiAutomationMs = SystemClock.elapsedRealtime() - connectT0;
        uiAutomation = ua;
        return uiAutomation;
    }

    private void shutdown() {
        try {
            stopVideoStreamInternal();
        } catch (Throwable ignored) {
        }
        try {
            stopAudioStreamInternal();
        } catch (Throwable ignored) {
        }
        try {
            stopInputFastInternal();
        } catch (Throwable ignored) {
        }
        try {
            uhidManager.destroyAll();
        } catch (Throwable ignored) {
        }
        // Release all managed virtual displays cleanly (removing tasks first so none leak to display 0).
        List<Integer> ids = new ArrayList<>(virtualDisplays.keySet());
        for (Integer id : ids) {
            try {
                destroyVirtualDisplayInternal(id);
            } catch (Throwable ignored) {
            }
        }
        try {
            axExecutor.shutdownNow();
        } catch (Throwable ignored) {
        }
        resetUiAutomation();
    }

    private void clearAxCache(UiAutomation ua, boolean forceClear) {
        if (!forceClear && eventListenerActive && !axCacheDirty.getAndSet(false)) {
            return;
        }
        axCacheDirty.set(false);
        if (Build.VERSION.SDK_INT >= 34) {
            try {
                Method clearCache = UiAutomation.class.getMethod("clearCache");
                Object ok = clearCache.invoke(ua);
                if (Boolean.TRUE.equals(ok)) {
                    return;
                }
            } catch (Throwable ignored) {
            }
        }
        // Fallback cache reset for API < 34
        try {
            AccessibilityServiceInfo info = ua.getServiceInfo();
            if (info != null) {
                ua.setServiceInfo(info);
            }
        } catch (Throwable ignored) {
        }
    }

    private void clearAxCache(UiAutomation ua) {
        clearAxCache(ua, true);
    }

    // ------------------------------------------------------------------
    // Window / root collection (P0-AH-05) with Binder-safe recycling (P0-AH-04)
    // ------------------------------------------------------------------

    private static void recycleNode(AccessibilityNodeInfo n) {
        if (n != null && Build.VERSION.SDK_INT < 33) {
            try {
                n.recycle();
            } catch (Throwable ignored) {
            }
        }
    }

    private static void recycleWindow(AccessibilityWindowInfo w) {
        if (w != null && Build.VERSION.SDK_INT < 33) {
            try {
                w.recycle();
            } catch (Throwable ignored) {
            }
        }
    }

    private static void releaseRoots(RootSet rs) {
        if (rs == null) {
            return;
        }
        for (RootEntry e : rs.entries) {
            recycleNode(e.root);
        }
    }

    private static AccessibilityNodeInfo windowRoot(AccessibilityWindowInfo win) {
        if (Build.VERSION.SDK_INT >= 33) {
            int[] strategies = new int[]{
                AccessibilityNodeInfo.FLAG_PREFETCH_DESCENDANTS_HYBRID | AccessibilityNodeInfo.FLAG_PREFETCH_UNINTERRUPTIBLE,
                AccessibilityNodeInfo.FLAG_PREFETCH_DESCENDANTS_DEPTH_FIRST | AccessibilityNodeInfo.FLAG_PREFETCH_UNINTERRUPTIBLE,
            };
            for (int s : strategies) {
                try {
                    AccessibilityNodeInfo r = win.getRoot(s);
                    if (r != null) {
                        return r;
                    }
                } catch (Throwable ignored) {
                }
            }
        }
        return win.getRoot();
    }

    private void addWindow(RootSet rs, Set<Integer> seen, AccessibilityWindowInfo win, int dispKey) {
        if (win == null) {
            return;
        }
        try {
            int wid = win.getId();
            boolean active = win.isActive();
            if (active) {
                rs.activeFound = true;
            }
            if (!seen.add(wid)) {
                return;
            }
            AccessibilityNodeInfo root = windowRoot(win);
            if (root == null) {
                seen.remove(wid);
                return;
            }
            WinInfo wi = new WinInfo();
            wi.windowId = wid;
            wi.layer = win.getLayer();
            wi.type = win.getType();
            wi.active = active;
            wi.displayId = dispKey;
            if (Build.VERSION.SDK_INT >= 33) {
                try {
                    wi.displayId = win.getDisplayId();
                } catch (Throwable ignored) {
                }
            }
            Rect b = new Rect();
            win.getBoundsInScreen(b);
            wi.bounds = b;
            rs.entries.add(new RootEntry(root, wi));
        } catch (RuntimeException ignored) {
        } finally {
            recycleWindow(win);
        }
    }

    private RootSet collectRoots(UiAutomation ua, int targetDisplayId) {
        RootSet rs = new RootSet();
        Set<Integer> seen = new HashSet<>();
        if (Build.VERSION.SDK_INT >= 30) {
            try {
                Method m = UiAutomation.class.getMethod("getWindowsOnAllDisplays");
                Object res = m.invoke(ua);
                if (res instanceof SparseArray) {
                    @SuppressWarnings("unchecked")
                    SparseArray<List<AccessibilityWindowInfo>> all = (SparseArray<List<AccessibilityWindowInfo>>) res;
                    for (int d = 0; d < all.size(); d++) {
                        int dispKey = all.keyAt(d);
                        if (targetDisplayId >= 0 && dispKey != targetDisplayId) {
                            continue;
                        }
                        List<AccessibilityWindowInfo> wins = all.valueAt(d);
                        if (wins == null) {
                            continue;
                        }
                        for (AccessibilityWindowInfo win : wins) {
                            addWindow(rs, seen, win, dispKey);
                        }
                    }
                }
            } catch (Throwable ignored) {
            }
        }
        if (rs.entries.isEmpty() && targetDisplayId <= 0) {
            try {
                List<AccessibilityWindowInfo> wins = ua.getWindows();
                if (wins != null) {
                    for (AccessibilityWindowInfo win : wins) {
                        addWindow(rs, seen, win, 0);
                    }
                }
            } catch (Throwable ignored) {
            }
        }
        if (targetDisplayId <= 0) {
            // Always union the active-window root: a SystemUI bar window must not hide it.
            try {
                AccessibilityNodeInfo active = ua.getRootInActiveWindow();
                if (active != null) {
                    int wid = active.getWindowId();
                    rs.activeFound = true;
                    if (seen.add(wid)) {
                        WinInfo wi = new WinInfo();
                        wi.windowId = wid;
                        wi.type = AccessibilityWindowInfo.TYPE_APPLICATION;
                        wi.active = true;
                        wi.displayId = 0;
                        rs.entries.add(new RootEntry(active, wi));
                    } else {
                        recycleNode(active);
                    }
                }
            } catch (RuntimeException ignored) {
            }
        }
        Collections.sort(rs.entries, new Comparator<RootEntry>() {
            @Override
            public int compare(RootEntry a, RootEntry b) {
                boolean aa = a.win.type == AccessibilityWindowInfo.TYPE_APPLICATION;
                boolean bb = b.win.type == AccessibilityWindowInfo.TYPE_APPLICATION;
                if (aa != bb) {
                    return aa ? -1 : 1;
                }
                // Sort TYPE_APPLICATION windows by layer descending (highest layer first) so
                // non-focusable PopupWindow dropdowns/menus above an active Activity are never
                // sorted behind it and pruned; use `active` only as a tie-breaker (or when layer is unknown).
                if (a.win.layer >= 0 && b.win.layer >= 0) {
                    int byLayer = Integer.compare(b.win.layer, a.win.layer);
                    if (byLayer != 0) {
                        return byLayer;
                    }
                }
                if (aa && a.win.active != b.win.active) {
                    return a.win.active ? -1 : 1;
                }
                return Integer.compare(b.win.layer, a.win.layer);
            }
        });
        // Prune occluded lower-layer TYPE_APPLICATION windows per displayId using the highest
        // opaque fullscreen layer seen on that display. Higher-layer popups/dropdowns and the
        // active window are preserved; animating-out previous Activities underneath are pruned.
        Map<Integer, Integer> opaqueLayerByDisplay = new HashMap<>();
        Iterator<RootEntry> it = rs.entries.iterator();
        while (it.hasNext()) {
            RootEntry entry = it.next();
            if (entry.win.type != AccessibilityWindowInfo.TYPE_APPLICATION) {
                continue;
            }
            int winDisplayId = entry.win.displayId;
            Integer opaqueLayer = opaqueLayerByDisplay.get(winDisplayId);
            if (opaqueLayer != null && !entry.win.active && entry.win.layer < opaqueLayer) {
                recycleNode(entry.root);
                it.remove();
                continue;
            }
            Rect disp = displayRect(winDisplayId);
            boolean isFullscreen = false;
            if (entry.win.bounds != null && disp != null && disp.width() > 0 && disp.height() > 0) {
                if (entry.win.bounds.width() >= disp.width() * 0.85f
                        && entry.win.bounds.height() >= disp.height() * 0.85f) {
                    isFullscreen = true;
                }
            } else if (entry.win.active) {
                isFullscreen = true;
            }
            if (isFullscreen && entry.win.layer >= 0) {
                if (opaqueLayer == null || entry.win.layer > opaqueLayer) {
                    opaqueLayerByDisplay.put(winDisplayId, entry.win.layer);
                }
            }
        }
        return rs;
    }

    // ------------------------------------------------------------------
    // Display geometry
    // ------------------------------------------------------------------

    private Object ensureDisplayManagerService() {
        if (!displayManagerChecked) {
            synchronized (serviceInitLock) {
                if (!displayManagerChecked) {
                    Object svc = null;
                    try {
                        IBinder b = getServiceBinder("display");
                        if (b != null) {
                            Class<?> stub = Class.forName("android.hardware.display.IDisplayManager$Stub");
                            svc = stub.getMethod("asInterface", IBinder.class).invoke(null, b);
                        }
                    } catch (Throwable ignored) {
                        svc = null;
                    }
                    displayManagerService = svc;
                    displayManagerChecked = true;
                }
            }
        }
        return displayManagerService;
    }

    private Object queryDisplayInfo(int displayId) {
        Object dm = ensureDisplayManagerService();
        if (dm == null) {
            return null;
        }
        try {
            return dm.getClass().getMethod("getDisplayInfo", int.class).invoke(dm, displayId);
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static int intField(Object o, String name, int def) {
        try {
            Field f = o.getClass().getField(name);
            return f.getInt(o);
        } catch (Throwable ignored) {
            return def;
        }
    }

    private static float floatField(Object o, String name, float def) {
        try {
            Field f = o.getClass().getField(name);
            return f.getFloat(o);
        } catch (Throwable ignored) {
            return def;
        }
    }

    private static String stringField(Object o, String name) {
        try {
            Field f = o.getClass().getField(name);
            Object v = f.get(o);
            return v == null ? "" : v.toString();
        } catch (Throwable ignored) {
            return "";
        }
    }

    /** Real display rect for clipping (cached ~1s to follow rotation). */
    private Rect displayRect(int displayId) {
        long now = SystemClock.uptimeMillis();
        Object[] cached = displayRectCache.get(displayId);
        if (cached != null && now - (Long) cached[0] < 1000L) {
            return (Rect) cached[1];
        }
        Rect r = null;
        Object info = queryDisplayInfo(displayId);
        if (info != null) {
            int w = intField(info, "logicalWidth", 0);
            int h = intField(info, "logicalHeight", 0);
            if (w > 0 && h > 0) {
                r = new Rect(0, 0, w, h);
            }
        }
        if (r == null) {
            VirtualDisplayEntry e = virtualDisplays.get(displayId);
            if (e != null) {
                r = new Rect(0, 0, e.width, e.height);
            }
        }
        displayRectCache.put(displayId, new Object[]{now, r});
        return r;
    }

    // ------------------------------------------------------------------
    // Physical display power (clean-room reflection over SurfaceControl / DisplayControl)
    // ------------------------------------------------------------------
    private static final int POWER_MODE_OFF = 0;
    private static final int POWER_MODE_NORMAL = 2;

    private String setDisplayPowerJson(String payload) {
        String[] tok = payload == null ? new String[0] : payload.trim().split("[\\s,]+");
        if (tok.length < 1 || tok.length > 2 || tok[0].isEmpty()) {
            return errJson("INVALID_PARAMS", "Usage: set_display_power <mode 0|2|on|off> [displayId=0]");
        }
        String m = tok[0].toLowerCase(Locale.ROOT);
        if (m.startsWith("mode=")) {
            m = m.substring(5);
        }
        int mode;
        if ("off".equals(m) || "0".equals(m)) {
            mode = POWER_MODE_OFF;
        } else if ("on".equals(m) || "2".equals(m)) {
            mode = POWER_MODE_NORMAL;
        } else {
            return errJson("INVALID_PARAMS", "mode must be one of 0|2|on|off");
        }
        long displayId = 0L;
        if (tok.length == 2) {
            String d = tok[1].toLowerCase(Locale.ROOT);
            if (d.startsWith("displayid=")) {
                d = d.substring(10);
            }
            try {
                displayId = Long.parseLong(d);
            } catch (NumberFormatException e) {
                return errJson("INVALID_PARAMS", "displayId must be an integer");
            }
            if (displayId < 0) {
                return errJson("INVALID_PARAMS", "displayId must be >= 0");
            }
        }
        StringBuilder diag = new StringBuilder();
        IBinder token = resolveDisplayToken(displayId, diag);
        if (token != null) {
            try {
                Class<?> sc = Class.forName("android.view.SurfaceControl");
                Method set = sc.getDeclaredMethod("setDisplayPowerMode", IBinder.class, int.class);
                set.setAccessible(true);
                set.invoke(null, token, mode);
                return "{\"ok\":true,\"mode\":" + mode + ",\"power_on\":" + (mode == POWER_MODE_NORMAL)
                        + ",\"display_id\":" + displayId + ",\"method\":\"SurfaceControl\"}";
            } catch (Throwable t) {
                Throwable root = unwrap(t);
                diag.append("SurfaceControl.setDisplayPowerMode: ")
                        .append(root.getClass().getSimpleName()).append(": ")
                        .append(root.getMessage()).append("; ");
            }
        }
        // API 35+ fallback: IDisplayManager.requestDisplayPower(int displayId, boolean on)
        if (Build.VERSION.SDK_INT >= 35 && displayId <= Integer.MAX_VALUE) {
            Object dm = ensureDisplayManagerService();
            if (dm != null) {
                try {
                    Method req = dm.getClass().getMethod("requestDisplayPower", int.class, boolean.class);
                    Object res = req.invoke(dm, (int) displayId, mode == POWER_MODE_NORMAL);
                    if (!(res instanceof Boolean) || (Boolean) res) {
                        return "{\"ok\":true,\"mode\":" + mode + ",\"power_on\":" + (mode == POWER_MODE_NORMAL)
                                + ",\"display_id\":" + displayId + ",\"method\":\"DisplayManager\"}";
                    }
                    diag.append("DisplayManager.requestDisplayPower returned false; ");
                } catch (Throwable t) {
                    Throwable root = unwrap(t);
                    diag.append("DisplayManager.requestDisplayPower: ")
                            .append(root.getClass().getSimpleName()).append(": ")
                            .append(root.getMessage()).append("; ");
                }
            }
        }
        return errJson("DISPLAY_POWER_UNSUPPORTED",
                "Unable to set display power on API " + Build.VERSION.SDK_INT + " (" + Build.MANUFACTURER
                        + "): " + diag);
    }

    /** Non-invasive IPowerManager.userActivity(displayId, uptimeMillis, 0, 0) keep-active pulse. */
    private boolean pulseUserActivity(int displayId) {
        Object pm = ensurePowerService();
        if (pm == null) {
            return false;
        }
        long now = SystemClock.uptimeMillis();
        // API 30+ per-display signature: userActivity(int displayId, long eventTime, int event, int flags)
        try {
            Method m = pm.getClass().getMethod("userActivity", int.class, long.class, int.class, int.class);
            m.invoke(pm, displayId, now, 0, 0);
            return true;
        } catch (Throwable ignored) {
        }
        // Fallback 3-arg signature for API 29 or OEMs lacking per-display overload
        if (displayId <= 0) {
            try {
                Method m = pm.getClass().getMethod("userActivity", long.class, int.class, int.class);
                m.invoke(pm, now, 0, 0);
                return true;
            } catch (Throwable ignored) {
            }
        }
        return false;
    }

    private String keepActiveJson(String payload) {
        int displayId = 0;
        if (payload != null && !payload.trim().isEmpty()) {
            String t = payload.trim();
            if (t.startsWith("{")) {
                try {
                    JSONObject obj = new JSONObject(t);
                    if (obj.has("display_id") && !obj.isNull("display_id")) {
                        displayId = obj.getInt("display_id");
                    } else if (obj.has("displayId") && !obj.isNull("displayId")) {
                        displayId = obj.getInt("displayId");
                    }
                } catch (Throwable e) {
                    return errJson("INVALID_PARAMS", "Invalid keep_active JSON payload: " + e.getMessage());
                }
            } else {
                Integer parsed = parseDisplayIdArg(t);
                if (parsed == null) {
                    return errJson("INVALID_PARAMS", "keep_active displayId must be a non-negative integer");
                }
                displayId = parsed;
            }
        }
        if (displayId < 0) {
            return errJson("INVALID_PARAMS", "keep_active displayId must be >= 0");
        }
        boolean pulsed = pulseUserActivity(displayId);
        if (!pulsed) {
            return errJson("KEEP_ACTIVE_UNSUPPORTED",
                    "IPowerManager.userActivity failed for display " + displayId);
        }
        return "{\"ok\":true,\"display_id\":" + displayId + ",\"pulsed\":true}";
    }

    /** Resolves the SurfaceControl display token for displayId (0 = built-in/internal; else a physical display id). */
    private static IBinder resolveDisplayToken(long displayId, StringBuilder diag) {
        // Strategy A (API 34+): DisplayControl in services.jar.
        if (Build.VERSION.SDK_INT >= 34) {
            try {
                Class<?> dc = loadDisplayControlClass();
                IBinder t = tokenFromClass(dc, displayId);
                if (t != null) {
                    return t;
                }
                diag.append("DisplayControl: no token; ");
            } catch (Throwable t) {
                diag.append("DisplayControl: ").append(unwrap(t)).append("; ");
            }
        }
        // Strategy B (API 29+; also tried on 34+ if present): SurfaceControl physical ids.
        if (Build.VERSION.SDK_INT >= 29) {
            try {
                Class<?> sc = Class.forName("android.view.SurfaceControl");
                IBinder t = tokenFromClass(sc, displayId);
                if (t != null) {
                    return t;
                }
                if (displayId == 0L) {
                    Method internal = sc.getDeclaredMethod("getInternalDisplayToken");
                    internal.setAccessible(true);
                    Object o = internal.invoke(null);
                    if (o instanceof IBinder) {
                        return (IBinder) o;
                    }
                }
                diag.append("SurfaceControl: no token; ");
            } catch (Throwable t) {
                diag.append("SurfaceControl: ").append(unwrap(t)).append("; ");
            }
        }
        // Strategy C (API 28 and below): legacy built-in display.
        if (displayId == 0L) {
            try {
                Class<?> sc = Class.forName("android.view.SurfaceControl");
                Method builtIn = sc.getDeclaredMethod("getBuiltInDisplay", int.class);
                builtIn.setAccessible(true);
                Object o = builtIn.invoke(null, 0);
                if (o instanceof IBinder) {
                    return (IBinder) o;
                }
                diag.append("getBuiltInDisplay: null; ");
            } catch (Throwable t) {
                diag.append("getBuiltInDisplay: ").append(unwrap(t).getClass().getSimpleName()).append("; ");
            }
        }
        return null;
    }

    private static IBinder tokenFromClass(Class<?> cls, long displayId) throws Exception {
        Method ids = cls.getDeclaredMethod("getPhysicalDisplayIds");
        ids.setAccessible(true);
        long[] all = (long[]) ids.invoke(null);
        if (all == null || all.length == 0) {
            return null;
        }
        long target = all[0];
        if (displayId != 0L) {
            boolean found = false;
            for (long id : all) {
                if (id == displayId) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                return null;
            }
            target = displayId;
        }
        Method tokenM = cls.getDeclaredMethod("getPhysicalDisplayToken", long.class);
        tokenM.setAccessible(true);
        Object o = tokenM.invoke(null, target);
        return o instanceof IBinder ? (IBinder) o : null;
    }

    private static final Object DISPLAY_CONTROL_LOCK = new Object();
    private static volatile Class<?> cachedDisplayControlClass;
    private static volatile boolean displayControlChecked;
    private static volatile Throwable displayControlError;

    private static Class<?> loadDisplayControlClass() throws Exception {
        Class<?> cached = cachedDisplayControlClass;
        if (cached != null) {
            return cached;
        }
        if (displayControlChecked) {
            Throwable err = displayControlError;
            if (err instanceof Exception) {
                throw (Exception) err;
            }
            if (err != null) {
                throw new RuntimeException(err);
            }
            throw new ClassNotFoundException("com.android.server.display.DisplayControl unavailable");
        }
        synchronized (DISPLAY_CONTROL_LOCK) {
            cached = cachedDisplayControlClass;
            if (cached != null) {
                return cached;
            }
            if (displayControlChecked) {
                Throwable err = displayControlError;
                if (err instanceof Exception) {
                    throw (Exception) err;
                }
                if (err != null) {
                    throw new RuntimeException(err);
                }
                throw new ClassNotFoundException("com.android.server.display.DisplayControl unavailable");
            }
            final String name = "com.android.server.display.DisplayControl";
            try {
                try {
                    cached = Class.forName(name);
                } catch (ClassNotFoundException ignored) {
                    // services.jar is not on the shell classpath on Android 14+; load it and its native library once.
                    try {
                        System.loadLibrary("android_servers");
                    } catch (Throwable ignored2) {
                    }
                    Class<?> dexLoader = Class.forName("dalvik.system.DexClassLoader");
                    Object cl = dexLoader.getConstructor(String.class, String.class, String.class, ClassLoader.class)
                            .newInstance("/system/framework/services.jar", null, null, ClassLoader.getSystemClassLoader());
                    cached = (Class<?>) ClassLoader.class.getDeclaredMethod("loadClass", String.class).invoke(cl, name);
                }
                cachedDisplayControlClass = cached;
                displayControlChecked = true;
                return cached;
            } catch (Throwable t) {
                displayControlError = t;
                displayControlChecked = true;
                if (t instanceof Exception) {
                    throw (Exception) t;
                }
                throw new RuntimeException(t);
            }
        }
    }

    private String displayInfoJson(String payload) {
        Integer id = parseDisplayIdArg(payload);
        if (id == null) {
            return errJson("INVALID_ARGS", "display_info requires a non-negative `<displayId>`");
        }
        Object info = queryDisplayInfo(id);
        if (info == null) {
            return errJson("DISPLAY_NOT_FOUND", "IDisplayManager.getDisplayInfo returned null for display " + id);
        }
        StringBuilder sb = new StringBuilder();
        sb.append("{\"ok\":true,\"display_id\":").append(id);
        sb.append(",\"width\":").append(intField(info, "logicalWidth", 0));
        sb.append(",\"height\":").append(intField(info, "logicalHeight", 0));
        sb.append(",\"density_dpi\":").append(intField(info, "logicalDensityDpi", 0));
        sb.append(",\"rotation\":").append(intField(info, "rotation", 0));
        float rate = floatField(info, "renderFrameRate", 0f);
        if (!(rate > 0f)) {
            rate = floatField(info, "refreshRate", 0f);
        }
        sb.append(",\"refresh_rate\":").append(Float.isFinite(rate) ? Float.toString(rate) : "0");
        sb.append(",\"state\":").append(intField(info, "state", 0));
        sb.append(",\"type\":").append(intField(info, "type", 0));
        sb.append(",\"flags\":").append(intField(info, "flags", 0));
        sb.append(",\"layer_stack\":").append(intField(info, "layerStack", -1));
        sb.append(",\"owner_uid\":").append(intField(info, "ownerUid", -1));
        sb.append(",\"owner_package\":").append(jsonStr(stringField(info, "ownerPackageName")));
        sb.append(",\"name\":").append(jsonStr(stringField(info, "name")));
        sb.append('}');
        return sb.toString();
    }

    private static boolean isWindowStateMarkerLine(String line) {
        return line.contains("Display: mDisplayId=")
                || line.contains("mDisplayId=")
                || line.contains("Window #")
                || line.contains("mViewVisibility=")
                || line.contains("isOnScreen=")
                || line.contains("isVisible=")
                || line.contains("mHasSurface=")
                || line.contains("mSecure=")
                || line.contains("FLAG_SECURE")
                || line.contains("mCurrentFocus=")
                || line.contains("mFocusedApp=");
    }

    private static boolean isActivityStateMarkerLine(String line) {
        return line.contains("Display #")
                || line.contains("Display: mDisplayId=")
                || line.contains("topResumedActivity")
                || line.contains("mResumedActivity")
                || line.contains("ResumedActivity")
                || line.contains("Hist #")
                || line.contains("Hist  #")
                || line.contains("ProcessRecord{");
    }

    /**
     * Dump an Android system service over in-process Binder IPC (`IBinder.dump`) into a pipe
     * and filter only the exact marker lines required by `parse_flag_secure` / `parse_foreground_state`.
     * Returns `null` if the service is unavailable or produced zero raw lines so callers fail closed
     * back to `adb shell dumpsys`.
     */
    private static String dumpBinderFiltered(String serviceName, String[] args, boolean windowMode) {
        IBinder binder;
        try {
            binder = getServiceBinder(serviceName);
        } catch (Throwable t) {
            return null;
        }
        if (binder == null) {
            return null;
        }
        ParcelFileDescriptor[] pipe;
        try {
            pipe = ParcelFileDescriptor.createPipe();
        } catch (Throwable t) {
            return null;
        }
        final ParcelFileDescriptor readPfd = pipe[0];
        final ParcelFileDescriptor writePfd = pipe[1];
        final AtomicBoolean dumpThrew = new AtomicBoolean(false);
        Thread writer = new Thread(() -> {
            try {
                binder.dump(writePfd.getFileDescriptor(), args);
            } catch (Throwable t) {
                dumpThrew.set(true);
            } finally {
                try {
                    writePfd.close();
                } catch (Throwable ignored) {
                }
            }
        }, "agent-binder-dump");
        writer.setDaemon(true);
        writer.start();

        StringBuilder filtered = new StringBuilder(1024);
        int rawLines = 0;
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(new ParcelFileDescriptor.AutoCloseInputStream(readPfd), StandardCharsets.UTF_8),
                8192)) {
            String line;
            while ((line = br.readLine()) != null) {
                rawLines++;
                if (rawLines > 65536) {
                    break;
                }
                if (windowMode ? isWindowStateMarkerLine(line) : isActivityStateMarkerLine(line)) {
                    filtered.append(line).append('\n');
                }
            }
        } catch (Throwable t) {
            return null;
        } finally {
            try {
                writer.join(1500);
            } catch (InterruptedException ie) {
                Thread.currentThread().interrupt();
            }
        }
        if (dumpThrew.get() && rawLines == 0) {
            return null;
        }
        if (rawLines == 0) {
            return null;
        }
        return filtered.toString();
    }

    private String windowStateJson(String payload) {
        boolean includeActivities = payload != null && payload.contains("activities");
        String windows = dumpBinderFiltered("window", new String[]{"windows"}, true);
        if (windows == null) {
            return errJson("WINDOW_STATE_UNAVAILABLE", "In-process WindowManagerService binder dump unavailable");
        }
        if (!windows.contains("mCurrentFocus=")) {
            String displays = dumpBinderFiltered("window", new String[]{"displays"}, true);
            if (displays != null && !displays.isEmpty()) {
                windows = windows + displays;
            }
        }
        String activities = "";
        if (includeActivities) {
            String act = dumpBinderFiltered("activity", new String[]{"activities"}, false);
            if (act != null) {
                activities = act;
            }
        }
        return "{\"ok\":true,\"windows\":" + jsonStr(windows)
                + ",\"activities\":" + jsonStr(activities) + "}";
    }

    // ------------------------------------------------------------------
    // AX tree dump
    // ------------------------------------------------------------------

    private String axSeqJson() {
        return "{\"ok\":true,\"seq\":" + axEventSeq.get()
                + ",\"dirty\":" + axCacheDirty.get()
                + ",\"event_listener\":" + eventListenerActive + "}";
    }

    private String buildLiveToastsJson() {
        StringBuilder sb = new StringBuilder();
        long now = SystemClock.uptimeMillis();
        int toastCount = 0;
        synchronized (recentToasts) {
            Iterator<ToastRecord> it = recentToasts.iterator();
            while (it.hasNext()) {
                ToastRecord tr = it.next();
                if (tr.expiresAtMs < now) {
                    it.remove();
                    continue;
                }
                if (toastCount > 0) {
                    sb.append(',');
                }
                toastCount++;
                sb.append("{\"text\":").append(jsonStr(tr.text))
                  .append(",\"package\":").append(jsonStr(tr.pkg)).append('}');
            }
        }
        return sb.toString();
    }

    private String dumpAccessibilityTree(String payload) throws Exception {
        int targetDisplayId = -1;
        boolean forceClear = true;
        long timeoutMs = AX_DEFAULT_TIMEOUT_MS;
        int maxNodes = AX_DEFAULT_MAX_NODES;
        if (payload != null && !payload.trim().isEmpty()) {
            String[] parts = payload.trim().split("\\s+");
            try {
                targetDisplayId = Integer.parseInt(parts[0]);
            } catch (Throwable ignored) {
            }
            if (parts.length >= 2) {
                forceClear = !"0".equals(parts[1]) && !"false".equalsIgnoreCase(parts[1]);
            }
            if (parts.length >= 3) {
                try {
                    timeoutMs = Math.max(300L, Math.min(30000L, Long.parseLong(parts[2])));
                } catch (Throwable ignored) {
                }
            }
            if (parts.length >= 4) {
                try {
                    maxNodes = Math.max(16, Math.min(20000, Integer.parseInt(parts[3])));
                } catch (Throwable ignored) {
                }
            }
        }
        final int fDisplay = targetDisplayId;
        final boolean fForce = forceClear;
        final int fMax = maxNodes;
        return runAxSingleFlight("dump:" + targetDisplayId + ":" + maxNodes, timeoutMs,
                () -> dumpAccessibilityTreeInner(fDisplay, fForce, fMax));
    }

    private String dumpAccessibilityTreeInner(int targetDisplayId, boolean forceClear, int maxNodes) throws Exception {
        UiAutomation ua = ensureUiAutomation();
        final String cacheKey = targetDisplayId + ":" + maxNodes;
        long treeSeqBefore = axTreeSeq.get();
        if (!forceClear && eventListenerActive && !axCacheDirty.get()) {
            AxCacheEntry cached = axCacheMap.get(cacheKey);
            if (cached != null && cached.treeSeq == treeSeqBefore) {
                String toastsJson = buildLiveToastsJson();
                long curEventSeq = axEventSeq.get();
                return new StringBuilder(cached.prefixJson.length() + toastsJson.length() + cached.suffixJson.length() + 32)
                        .append(cached.prefixJson)
                        .append(toastsJson)
                        .append(cached.suffixJson)
                        .append(",\"ax_seq\":").append(curEventSeq).append('}')
                        .toString();
            }
        }
        clearAxCache(ua, forceClear);
        long treeSeqCaptured = axTreeSeq.get();
        long eventSeqCaptured = axEventSeq.get();
        RootSet rs = collectRoots(ua, targetDisplayId);
        for (int attempt = 0; attempt < 10; attempt++) {
            boolean needRetry = rs.entries.isEmpty() || (targetDisplayId <= 0 && !rs.activeFound && attempt < 3);
            if (!needRetry) {
                break;
            }
            try {
                Thread.sleep(60);
            } catch (InterruptedException ie) {
                Thread.currentThread().interrupt();
                break;
            }
            clearAxCache(ua, true);
            RootSet next = collectRoots(ua, targetDisplayId);
            if (next.entries.size() >= rs.entries.size()) {
                releaseRoots(rs);
                rs = next;
            } else {
                releaseRoots(next);
            }
        }
        StringBuilder sb = new StringBuilder(16384);
        sb.append("{\"ok\":true,\"api\":").append(Build.VERSION.SDK_INT);
        if (targetDisplayId >= 0) {
            sb.append(",\"display_id\":").append(targetDisplayId);
        }
        sb.append(",\"nodes\":[");
        WalkCtx ctx = new WalkCtx(sb, maxNodes);
        Rect imeBounds = null;
        try {
            for (RootEntry entry : rs.entries) {
                if (ctx.count >= ctx.maxNodes) {
                    ctx.truncated = true;
                    break;
                }
                ctx.win = entry.win;
                ctx.displayRect = displayRect(entry.win.displayId);
                ctx.path.clear();
                if (entry.win.type == AccessibilityWindowInfo.TYPE_INPUT_METHOD && entry.win.bounds != null
                        && !entry.win.bounds.isEmpty()) {
                    boolean floating = ctx.displayRect != null
                            && entry.win.bounds.width() < ctx.displayRect.width() * 0.9f;
                    if (!floating && (imeBounds == null || entry.win.bounds.top < imeBounds.top)) {
                        imeBounds = new Rect(entry.win.bounds);
                    }
                }
                try {
                    walkNode(entry.root, 0, 0, 0, "0", ctx);
                } catch (RuntimeException e) {
                    ctx.errors++;
                }
            }
        } finally {
            releaseRoots(rs);
        }
        sb.append("],\"toasts\":[");
        String prefixJson = sb.toString();

        StringBuilder tail = new StringBuilder(128);
        tail.append("],\"truncated\":").append(ctx.truncated);
        tail.append(",\"walk_errors\":").append(ctx.errors);
        tail.append(",\"ime_bounds\":");
        if (imeBounds != null) {
            tail.append(rectJson(imeBounds));
        } else {
            tail.append("null");
        }
        String suffixJson = tail.toString();

        if (!axCacheDirty.get() && axTreeSeq.get() == treeSeqCaptured && !ctx.truncated) {
            if (axCacheMap.size() >= MAX_AX_CACHE_ENTRIES && !axCacheMap.containsKey(cacheKey)) {
                axCacheMap.clear();
            }
            axCacheMap.put(cacheKey, new AxCacheEntry(treeSeqCaptured, prefixJson, suffixJson));
        }
        String toastsJson = buildLiveToastsJson();
        long finalEventSeq = Math.max(eventSeqCaptured, axEventSeq.get());
        return new StringBuilder(prefixJson.length() + toastsJson.length() + suffixJson.length() + 32)
                .append(prefixJson)
                .append(toastsJson)
                .append(suffixJson)
                .append(",\"ax_seq\":").append(finalEventSeq).append('}')
                .toString();
    }

    private static String rectJson(Rect r) {
        return "{\"x\":" + r.left + ",\"y\":" + r.top + ",\"width\":" + Math.max(0, r.width())
                + ",\"height\":" + Math.max(0, r.height()) + "}";
    }

    /** Framework subtree flags introduced by this node's class (WebView / Flutter / Compose host views). */
    private static int frameworkFlagsForClass(String cls) {
        int f = 0;
        if (cls.contains("WebView")) {
            f |= FW_WEBVIEW;
        }
        if (cls.startsWith("io.flutter.") || cls.contains("FlutterView")) {
            f |= FW_FLUTTER;
        }
        if (cls.startsWith("androidx.compose.ui.platform.") || cls.endsWith("ComposeView")) {
            f |= FW_COMPOSE;
        }
        return f;
    }

    private static String frameworkName(int fw) {
        if ((fw & FW_WEBVIEW) != 0) {
            return "webview";
        }
        if ((fw & FW_FLUTTER) != 0) {
            return "flutter";
        }
        if ((fw & FW_COMPOSE) != 0) {
            return "compose";
        }
        return "";
    }

    private void walkNode(AccessibilityNodeInfo node, int index, int depth, int inheritedFw, String indexPath,
                          WalkCtx ctx) {
        if (node == null || depth > (inheritedFw != 0 ? AX_MAX_DEPTH_EMBEDDED : AX_MAX_DEPTH)) {
            return;
        }
        if (ctx.count >= ctx.maxNodes) {
            ctx.truncated = true;
            return;
        }
        if (!ctx.path.add(node)) {
            return; // cycle guard on the active path (equality = source node id + window)
        }
        try {
            String cls;
            int childCount;
            String json;
            int fw;
            try {
                cls = charSeqStr(node.getClassName());
                int own = frameworkFlagsForClass(cls);
                fw = inheritedFw | own;
                boolean frameworkRoot = (own & ~inheritedFw) != 0;
                // Refresh a WebView container ONCE at its root before child/extras queries,
                // avoiding a per-DOM-node Binder IPC storm across hundreds of descendants.
                if (frameworkRoot && (fw & FW_WEBVIEW) != 0) {
                    try {
                        node.refresh();
                    } catch (Throwable ignored) {
                    }
                }
                childCount = node.getChildCount();
                json = emitNodeJson(node, index, depth, fw, frameworkRoot, indexPath, childCount, ctx);
            } catch (RuntimeException e) {
                ctx.errors++;
                return;
            }
            if (ctx.count > 0) {
                ctx.sb.append(',');
            }
            ctx.count++;
            ctx.sb.append(json);

            for (int i = 0; i < childCount; i++) {
                if (ctx.count >= ctx.maxNodes) {
                    ctx.truncated = true;
                    break;
                }
                AccessibilityNodeInfo child = null;
                try {
                    child = node.getChild(i);
                    if (child != null) {
                        walkNode(child, i, depth + 1, fw, indexPath + "." + i, ctx);
                    }
                } catch (RuntimeException e) {
                    ctx.errors++;
                } finally {
                    recycleNode(child);
                }
            }
        } finally {
            ctx.path.remove(node);
        }
    }

    private static boolean hasActionId(List<AccessibilityNodeInfo.AccessibilityAction> actions, int id) {
        for (AccessibilityNodeInfo.AccessibilityAction a : actions) {
            if (a.getId() == id) {
                return true;
            }
        }
        return false;
    }

    private String emitNodeJson(AccessibilityNodeInfo node, int index, int depth, int fw, boolean frameworkRoot,
                                String indexPath, int childCount, WalkCtx ctx) {
        boolean nextWebView = (fw & FW_WEBVIEW) != 0;
        // WebView root is already refreshed once in walkNode; never trigger per-descendant Binder refresh
        // storms inside WebViews. Only refresh Compose-tagged virtual nodes, and read full extras AFTER refresh.
        String testTag = "";
        String roleDesc = "";
        String webRole = "";
        String targetUrl = "";
        try {
            Bundle extras = node.getExtras();
            if (extras != null) {
                CharSequence tag = extras.getCharSequence(COMPOSE_TEST_TAG_KEY);
                if (tag != null) {
                    testTag = tag.toString();
                }
            }
            if (!nextWebView && !testTag.isEmpty()) {
                try {
                    node.refresh();
                    extras = node.getExtras();
                } catch (Throwable ignored) {
                }
            }
            if (extras != null) {
                CharSequence tag = extras.getCharSequence(COMPOSE_TEST_TAG_KEY);
                if (tag != null) {
                    testTag = tag.toString();
                }
                CharSequence rd = extras.getCharSequence(ROLE_DESCRIPTION_KEY);
                if (rd != null) {
                    roleDesc = rd.toString();
                }
                CharSequence cr = extras.getCharSequence(CHROME_ROLE_KEY);
                if (cr != null) {
                    webRole = cr.toString();
                }
                CharSequence tu = extras.getCharSequence(TARGET_URL_KEY);
                if (tu != null) {
                    targetUrl = tu.toString();
                }
            }
        } catch (Throwable ignored) {
        }

        Rect bounds = new Rect();
        node.getBoundsInScreen(bounds);
        // P1-AH-02: clip to window and display rects; empty intersection => not visible.
        boolean clippedOut = false;
        Rect clipped = new Rect(bounds);
        Rect winB = ctx.win != null ? ctx.win.bounds : null;
        if (winB != null && !winB.isEmpty() && !clipped.intersect(winB)) {
            clippedOut = true;
        }
        if (!clippedOut && ctx.displayRect != null && !ctx.displayRect.isEmpty() && !clipped.intersect(ctx.displayRect)) {
            clippedOut = true;
        }
        Rect outBounds = clippedOut ? bounds : clipped;

        boolean password = node.isPassword();
        String pkg = charSeqStr(node.getPackageName());
        String cls = charSeqStr(node.getClassName());
        String desc = charSeqStr(node.getContentDescription());
        String resId = node.getViewIdResourceName() != null ? node.getViewIdResourceName() : "";
        String hint = "";
        boolean showingHint = false;
        if (Build.VERSION.SDK_INT >= 26) {
            hint = charSeqStr(node.getHintText());
            showingHint = node.isShowingHintText();
        }
        if (!testTag.isEmpty()) {
            resId = testTag; // Compose testTag takes precedence over synthesized ids
        }

        CharSequence rawText = node.getText();
        // Mandatory password redaction at source; also suppress placeholder hint text from `text`.
        String text = (password || showingHint) ? "" : charSeqStr(rawText);

        boolean haveRange = false;
        float rMin = 0f;
        float rMax = 0f;
        float rCur = 0f;
        try {
            AccessibilityNodeInfo.RangeInfo ri = node.getRangeInfo();
            if (ri != null) {
                rCur = ri.getCurrent();
                rMin = ri.getMin();
                rMax = ri.getMax();
                haveRange = Float.isFinite(rCur) && Float.isFinite(rMin) && Float.isFinite(rMax);
            }
        } catch (Throwable ignored) {
        }
        if (text.isEmpty() && !password && haveRange) {
            text = Float.toString(rCur);
        }

        String stateDesc = "";
        if (Build.VERSION.SDK_INT >= 30) {
            stateDesc = charSeqStr(node.getStateDescription());
        }
        String error = charSeqStr(node.getError());
        if (password) {
            error = "";
        }

        boolean clickable = node.isClickable();
        boolean longClickable = node.isLongClickable();
        boolean checkable = node.isCheckable();
        boolean editable = false;
        int inputType = 0;
        int maxTextLength = -1;
        boolean multiLine = false;
        String containerTitle = "";
        try {
            editable = node.isEditable();
            if (editable) {
                inputType = node.getInputType();
                maxTextLength = node.getMaxTextLength();
                multiLine = node.isMultiLine();
            }
        } catch (Throwable ignored) {
        }

        boolean canFwd = false;
        boolean canBack = false;
        boolean actionClick = false;
        boolean supportsSetText = false;
        boolean supportsPaste = false;
        StringBuilder customActions = null;
        try {
            List<AccessibilityNodeInfo.AccessibilityAction> actions = node.getActionList();
            if (actions != null) {
                actionClick = hasActionId(actions, AccessibilityNodeInfo.AccessibilityAction.ACTION_CLICK.getId());
                supportsSetText = hasActionId(actions, AccessibilityNodeInfo.AccessibilityAction.ACTION_SET_TEXT.getId());
                supportsPaste = hasActionId(actions, AccessibilityNodeInfo.AccessibilityAction.ACTION_PASTE.getId());
                canFwd = hasActionId(actions, AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_FORWARD.getId())
                        || hasActionId(actions, AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_DOWN.getId())
                        || hasActionId(actions, AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_RIGHT.getId());
                canBack = hasActionId(actions, AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_BACKWARD.getId())
                        || hasActionId(actions, AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_UP.getId())
                        || hasActionId(actions, AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_LEFT.getId());
                int shown = 0;
                for (AccessibilityNodeInfo.AccessibilityAction a : actions) {
                    int id = a.getId();
                    if (id > 0x00FFFFFF && (id >>> 24) != 0x01) {
                        CharSequence lbl = a.getLabel();
                        String name = lbl != null && lbl.length() > 0 ? lbl.toString() : Integer.toString(id);
                        if (customActions == null) {
                            customActions = new StringBuilder();
                        }
                        if (shown++ > 0) {
                            customActions.append(',');
                        }
                        customActions.append(jsonStr(name));
                        if (shown >= 16) {
                            break;
                        }
                    }
                }
            }
        } catch (Throwable ignored) {
        }

        // rev 4 cross-framework fidelity fields (each guarded; password nodes never expose free-form strings).
        boolean focusable = false;
        boolean heading = false;
        boolean screenReaderFocusable = false;
        boolean importantForA11y = true;
        String tooltip = "";
        String paneTitle = "";
        String uniqueId = "";
        try {
            focusable = node.isFocusable();
        } catch (Throwable ignored) {
        }
        try {
            importantForA11y = node.isImportantForAccessibility();
        } catch (Throwable ignored) {
        }
        if (Build.VERSION.SDK_INT >= 28) {
            try {
                heading = node.isHeading();
                screenReaderFocusable = node.isScreenReaderFocusable();
                if (!password) {
                    tooltip = charSeqStr(node.getTooltipText());
                    paneTitle = charSeqStr(node.getPaneTitle());
                }
            } catch (Throwable ignored) {
            }
        }
        if (Build.VERSION.SDK_INT >= 33 && !password) {
            try {
                uniqueId = charSeqStr(node.getUniqueId());
            } catch (Throwable ignored) {
            }
        }
        if (Build.VERSION.SDK_INT >= 34 && !password) {
            try {
                containerTitle = charSeqStr(node.getContainerTitle());
            } catch (Throwable ignored) {
            }
        }

        // Skip expensive getLabeledBy() Binder IPC on non-interactive/non-editable leaf nodes (One UI perf win).
        String labeledBy = "";
        boolean mayHaveLabel = childCount > 0 || editable || checkable || clickable
                || longClickable || focusable || haveRange || actionClick || supportsSetText;
        if (mayHaveLabel) {
            try {
                AccessibilityNodeInfo lb = node.getLabeledBy();
                if (lb != null) {
                    if (!lb.isPassword()) {
                        labeledBy = charSeqStr(lb.getText());
                        if (labeledBy.isEmpty()) {
                            labeledBy = charSeqStr(lb.getContentDescription());
                        }
                    }
                    recycleNode(lb);
                }
            } catch (Throwable ignored) {
            }
        }

        // CollectionInfo / CollectionItemInfo (prefetched on AccessibilityNodeInfo — zero extra Binder IPCs).
        int collectionRows = -1;
        int collectionCols = -1;
        boolean hasCollection = false;
        try {
            AccessibilityNodeInfo.CollectionInfo ci = node.getCollectionInfo();
            if (ci != null) {
                collectionRows = ci.getRowCount();
                collectionCols = ci.getColumnCount();
                hasCollection = collectionRows >= 0 || collectionCols >= 0;
            }
        } catch (Throwable ignored) {
        }
        int itemRow = -1;
        int itemCol = -1;
        boolean hasCollectionItem = false;
        try {
            AccessibilityNodeInfo.CollectionItemInfo cii = node.getCollectionItemInfo();
            if (cii != null) {
                itemRow = cii.getRowIndex();
                itemCol = cii.getColumnIndex();
                hasCollectionItem = itemRow >= 0 || itemCol >= 0;
            }
        } catch (Throwable ignored) {
        }

        StringBuilder spans = null;
        if (!password && !showingHint && rawText instanceof Spanned) {
            try {
                Spanned sp = (Spanned) rawText;
                ClickableSpan[] cs = sp.getSpans(0, sp.length(), ClickableSpan.class);
                if (cs != null && cs.length > 0) {
                    spans = new StringBuilder();
                    int shown = 0;
                    for (ClickableSpan c : cs) {
                        int s = sp.getSpanStart(c);
                        int e = sp.getSpanEnd(c);
                        if (s < 0 || e <= s) {
                            continue;
                        }
                        if (shown++ > 0) {
                            spans.append(',');
                        }
                        spans.append("{\"start\":").append(s).append(",\"end\":").append(e)
                             .append(",\"text\":").append(jsonStr(sp.subSequence(s, e).toString())).append('}');
                        if (shown >= 8) {
                            break;
                        }
                    }
                    if (shown == 0) {
                        spans = null;
                    }
                }
            } catch (Throwable ignored) {
                spans = null;
            }
        }

        StringBuilder sb = new StringBuilder(512);
        sb.append('{');
        sb.append("\"index\":").append(index);
        sb.append(",\"depth\":").append(depth);
        sb.append(",\"child_count\":").append(childCount);
        sb.append(",\"package\":").append(jsonStr(pkg));
        sb.append(",\"class_name\":").append(jsonStr(cls));
        sb.append(",\"text\":").append(jsonStr(text));
        sb.append(",\"content_desc\":").append(jsonStr(desc));
        sb.append(",\"resource_id\":").append(jsonStr(resId));
        sb.append(",\"hint\":").append(jsonStr(hint));
        sb.append(",\"bounds\":{\"x\":").append(outBounds.left)
          .append(",\"y\":").append(outBounds.top)
          .append(",\"width\":").append(Math.max(0, outBounds.width()))
          .append(",\"height\":").append(Math.max(0, outBounds.height())).append('}');
        sb.append(",\"clickable\":").append(clickable);
        sb.append(",\"long_clickable\":").append(longClickable);
        sb.append(",\"enabled\":").append(node.isEnabled());
        sb.append(",\"focused\":").append(node.isFocused());
        sb.append(",\"selected\":").append(node.isSelected());
        sb.append(",\"checked\":").append(node.isChecked());
        sb.append(",\"scrollable\":").append(node.isScrollable());
        sb.append(",\"editable\":").append(editable);
        sb.append(",\"password\":").append(password);
        sb.append(",\"visible\":").append(!clippedOut && (node.isVisibleToUser() || nextWebView));
        sb.append(",\"checkable\":").append(checkable);
        if (!stateDesc.isEmpty()) {
            sb.append(",\"state_desc\":").append(jsonStr(stateDesc));
        }
        if (!roleDesc.isEmpty()) {
            sb.append(",\"role_desc\":").append(jsonStr(roleDesc));
        }
        sb.append(",\"drawing_order\":").append(node.getDrawingOrder());
        if (ctx.win != null) {
            sb.append(",\"display_id\":").append(ctx.win.displayId);
            sb.append(",\"window_id\":").append(ctx.win.windowId);
            sb.append(",\"window_layer\":").append(ctx.win.layer);
            if (ctx.win.bounds != null) {
                sb.append(",\"window_bounds\":").append(rectJson(ctx.win.bounds));
            }
            sb.append(",\"is_ime\":").append(ctx.win.type == AccessibilityWindowInfo.TYPE_INPUT_METHOD);
        }
        sb.append(",\"can_scroll_forward\":").append(canFwd);
        sb.append(",\"can_scroll_backward\":").append(canBack);
        if (!error.isEmpty()) {
            sb.append(",\"error\":").append(jsonStr(error));
        }
        if (haveRange) {
            sb.append(",\"range_min\":").append(Float.toString(rMin));
            sb.append(",\"range_max\":").append(Float.toString(rMax));
            sb.append(",\"range_current\":").append(Float.toString(rCur));
        }
        if (!labeledBy.isEmpty()) {
            sb.append(",\"labeled_by\":").append(jsonStr(labeledBy));
        }
        if (!webRole.isEmpty()) {
            sb.append(",\"web_role\":").append(jsonStr(webRole));
        }
        if (!targetUrl.isEmpty()) {
            sb.append(",\"target_url\":").append(jsonStr(targetUrl));
        }
        if (!testTag.isEmpty()) {
            sb.append(",\"test_tag\":").append(jsonStr(testTag));
        }
        sb.append(",\"focusable\":").append(focusable);
        sb.append(",\"heading\":").append(heading);
        sb.append(",\"screen_reader_focusable\":").append(screenReaderFocusable);
        sb.append(",\"important_for_a11y\":").append(importantForA11y);
        sb.append(",\"action_click\":").append(actionClick);
        if (!tooltip.isEmpty()) {
            sb.append(",\"tooltip_text\":").append(jsonStr(tooltip));
        }
        if (!paneTitle.isEmpty()) {
            sb.append(",\"pane_title\":").append(jsonStr(paneTitle));
        }
        if (!uniqueId.isEmpty()) {
            sb.append(",\"unique_id\":").append(jsonStr(uniqueId));
        }
        if (customActions != null) {
            sb.append(",\"custom_actions\":[").append(customActions).append(']');
        }
        if (spans != null) {
            sb.append(",\"clickable_spans\":[").append(spans).append(']');
        }
        sb.append(",\"index_path\":").append(jsonStr(indexPath));
        if (editable || supportsSetText || supportsPaste) {
            sb.append(",\"supports_set_text\":").append(supportsSetText);
            sb.append(",\"supports_paste\":").append(supportsPaste);
        }
        if (inputType != 0) {
            sb.append(",\"input_type\":").append(inputType);
        }
        if (maxTextLength > 0) {
            sb.append(",\"max_text_length\":").append(maxTextLength);
        }
        if (multiLine) {
            sb.append(",\"multi_line\":true");
        }
        if (!containerTitle.isEmpty()) {
            sb.append(",\"container_title\":").append(jsonStr(containerTitle));
        }
        if (hasCollection) {
            sb.append(",\"collection\":{\"rows\":").append(collectionRows)
              .append(",\"cols\":").append(collectionCols).append('}');
        }
        if (hasCollectionItem) {
            sb.append(",\"collection_item\":{\"row\":").append(itemRow)
              .append(",\"col\":").append(itemCol).append('}');
        }
        String framework = frameworkName(fw);
        if (!framework.isEmpty()) {
            sb.append(",\"framework\":").append(jsonStr(framework));
            if ((fw & FW_WEBVIEW) != 0) {
                sb.append(",\"in_webview\":true");
            }
            if ((fw & FW_FLUTTER) != 0) {
                sb.append(",\"in_flutter\":true");
            }
            if ((fw & FW_COMPOSE) != 0) {
                sb.append(",\"in_compose\":true");
            }
            if (frameworkRoot) {
                sb.append(",\"framework_root\":true");
            }
        }
        sb.append('}');
        return sb.toString();
    }

    // ------------------------------------------------------------------
    // Service lookup with retry (P2-AH-04)
    // ------------------------------------------------------------------

    private static IBinder getServiceBinder(String name) throws Exception {
        Class<?> smCls = Class.forName("android.os.ServiceManager");
        Method getService = smCls.getMethod("getService", String.class);
        IBinder binder = null;
        for (int attempt = 0; attempt < 3; attempt++) {
            binder = (IBinder) getService.invoke(null, name);
            if (binder != null) {
                return binder;
            }
            if (attempt < 2) {
                Thread.sleep(150);
            }
        }
        return binder;
    }

    // ------------------------------------------------------------------
    // Zero-APK IClipboard (Android 9-16 reflection)
    // ------------------------------------------------------------------

    private synchronized Object ensureClipboardService() throws Exception {
        if (clipboardService != null) {
            return clipboardService;
        }
        IBinder binder = getServiceBinder("clipboard");
        if (binder == null) {
            throw new IllegalStateException("Clipboard binder service unavailable");
        }
        Class<?> stubCls = Class.forName("android.content.IClipboard$Stub");
        Method asInterface = stubCls.getMethod("asInterface", IBinder.class);
        clipboardService = asInterface.invoke(null, binder);
        return clipboardService;
    }

    private synchronized Object ensureSemClipboardService() {
        if (semClipboardChecked) {
            return semClipboardService;
        }
        semClipboardChecked = true;
        try {
            Class<?> smCls = Class.forName("android.os.ServiceManager");
            Method getService = smCls.getMethod("getService", String.class);
            IBinder binder = (IBinder) getService.invoke(null, "semclipboard");
            if (binder != null) {
                Class<?> stubCls = Class.forName("android.sec.clipboard.IClipboardService$Stub");
                Method asInterface = stubCls.getMethod("asInterface", IBinder.class);
                semClipboardService = asInterface.invoke(null, binder);
            }
        } catch (Throwable ignored) {
            semClipboardService = null;
        }
        return semClipboardService;
    }

    private String readSamsungClipboardFallback() {
        Object sem = ensureSemClipboardService();
        if (sem == null) {
            return "";
        }
        try {
            Method getClipData = sem.getClass().getMethod("getClipData", int.class);
            Object data = getClipData.invoke(sem, 1); // TYPE_TEXT = 1
            if (data != null) {
                Method getText = data.getClass().getMethod("getText");
                Object cs = getText.invoke(data);
                if (cs != null) {
                    return cs.toString();
                }
            }
        } catch (Throwable ignored) {
        }
        return "";
    }

    private boolean syncSamsungClipboard(String text, ClipData clip) {
        Object sem = ensureSemClipboardService();
        if (sem == null) {
            return false;
        }
        // Samsung One UI 1.x/2.x TextView reads semclipboard on KEYCODE_PASTE / Ctrl+V.
        try {
            Class<?> semTextCls = Class.forName("com.samsung.android.content.clipboard.data.SemTextClipData");
            Object semText = semTextCls.getDeclaredConstructor().newInstance();
            semTextCls.getMethod("setText", CharSequence.class).invoke(semText, text);
            Class<?> semBaseCls = Class.forName("com.samsung.android.content.clipboard.data.SemClipData");
            try {
                Method setClipData = sem.getClass().getMethod("setClipData", int.class, semBaseCls, String.class, int.class);
                setClipData.invoke(sem, 1, semText, SHELL_PACKAGE, 0);
                return true;
            } catch (Throwable ignored) {
            }
            try {
                Method setData = sem.getClass().getMethod("setData", int.class, semBaseCls, boolean.class, int.class);
                setData.invoke(sem, 1, semText, true, 0);
                return true;
            } catch (Throwable ignored) {
            }
        } catch (Throwable ignored) {
        }
        try {
            Method addClip = sem.getClass().getMethod("addClip", ClipData.class, int.class);
            addClip.invoke(sem, clip, 0);
            return true;
        } catch (Throwable ignored) {
        }
        return false;
    }

    private String getClipboardJson() throws Exception {
        Object svc = ensureClipboardService();
        ClipData clip = invokeGetPrimaryClip(svc);
        String text = "";
        if (clip != null && clip.getItemCount() > 0) {
            CharSequence cs = clip.getItemAt(0).getText();
            if (cs != null) {
                text = cs.toString();
            }
        }
        if (text.isEmpty()) {
            String semText = readSamsungClipboardFallback();
            if (!semText.isEmpty()) {
                text = semText;
            }
        }
        return "{\"ok\":true,\"text\":" + jsonStr(text) + "}";
    }

    private String setClipboardJson(String text) throws Exception {
        Object svc = ensureClipboardService();
        // P2-AH-01: skip the write (and clipboard-change toasts) when it already holds the target text.
        try {
            ClipData cur = invokeGetPrimaryClip(svc);
            if (cur != null && cur.getItemCount() > 0) {
                CharSequence cs = cur.getItemAt(0).getText();
                if (cs != null && text.contentEquals(cs)) {
                    return "{\"ok\":true,\"length\":" + text.length() + ",\"sem_synced\":false,\"unchanged\":true}";
                }
            }
        } catch (Throwable ignored) {
        }
        ClipData clip = ClipData.newPlainText("agent-android", text);
        invokeSetPrimaryClip(svc, clip);
        boolean semSynced = syncSamsungClipboard(text, clip);
        return "{\"ok\":true,\"length\":" + text.length() + ",\"sem_synced\":" + semSynced + ",\"unchanged\":false}";
    }

    /**
     * Dynamically binds IClipboard AIDL parameters across Android 9-17 & OEM variants
     * (String pkg / attributionTag / OEM extras, AttributionSource on API 31+, int userId/deviceId,
     * long flags, boolean userAction/sync) instead of hardcoded signature ladders.
     */
    private static Object[] bindClipboardArgs(Class<?>[] params, ClipData clip) {
        Object[] args = new Object[params.length];
        boolean usedClip = false;
        boolean usedPkg = false;
        for (int i = 0; i < params.length; i++) {
            Class<?> p = params[i];
            if (p == ClipData.class) {
                if (clip == null || usedClip) {
                    return null;
                }
                args[i] = clip;
                usedClip = true;
            } else if (p == String.class) {
                if (!usedPkg) {
                    args[i] = SHELL_PACKAGE;
                    usedPkg = true;
                } else {
                    args[i] = null;
                }
            } else if (Build.VERSION.SDK_INT >= 31 && p == AttributionSource.class) {
                try {
                    args[i] = new AttributionSource.Builder(SHELL_UID).setPackageName(SHELL_PACKAGE).build();
                } catch (Throwable t) {
                    return null;
                }
            } else if (p == int.class || p == Integer.class) {
                args[i] = 0;
            } else if (p == long.class || p == Long.class) {
                args[i] = 0L;
            } else if (p == boolean.class || p == Boolean.class) {
                args[i] = Boolean.TRUE;
            } else {
                return null;
            }
        }
        if (clip != null && !usedClip) {
            return null;
        }
        return args;
    }

    private ClipData invokeGetPrimaryClip(Object svc) throws Exception {
        Throwable lastErr = null;
        for (Method m : svc.getClass().getMethods()) {
            if (!"getPrimaryClip".equals(m.getName()) || m.isSynthetic() || m.isBridge()) {
                continue;
            }
            if (!ClipData.class.isAssignableFrom(m.getReturnType())) {
                continue;
            }
            Object[] args = bindClipboardArgs(m.getParameterTypes(), null);
            if (args == null) {
                continue;
            }
            try {
                return (ClipData) m.invoke(svc, args);
            } catch (Throwable t) {
                lastErr = t;
            }
        }
        throw new UnsupportedOperationException("No compatible IClipboard.getPrimaryClip signature matched API "
                + Build.VERSION.SDK_INT + (lastErr != null ? ": " + unwrap(lastErr) : ""));
    }

    private void invokeSetPrimaryClip(Object svc, ClipData clip) throws Exception {
        Throwable lastErr = null;
        for (Method m : svc.getClass().getMethods()) {
            if (!"setPrimaryClip".equals(m.getName()) || m.isSynthetic() || m.isBridge()) {
                continue;
            }
            Object[] args = bindClipboardArgs(m.getParameterTypes(), clip);
            if (args == null) {
                continue;
            }
            try {
                m.invoke(svc, args);
                return;
            } catch (Throwable t) {
                lastErr = t;
            }
        }
        throw new UnsupportedOperationException("No compatible IClipboard.setPrimaryClip signature matched API "
                + Build.VERSION.SDK_INT + (lastErr != null ? ": " + unwrap(lastErr) : ""));
    }

    // ------------------------------------------------------------------
    // Zero-APK InputManager injection (Android 8-16)
    // ------------------------------------------------------------------

    private synchronized void ensureInputManager() throws Exception {
        if (inputManager != null && injectInputEventMethod != null) {
            return;
        }
        for (String clsName : new String[]{
            "android.hardware.input.InputManagerGlobal",
            "android.hardware.input.InputManager",
        }) {
            try {
                Class<?> cls = Class.forName(clsName);
                Method getInstance = cls.getMethod("getInstance");
                Object inst = getInstance.invoke(null);
                if (inst != null) {
                    Method inject = cls.getMethod("injectInputEvent", InputEvent.class, int.class);
                    inputManager = inst;
                    injectInputEventMethod = inject;
                    if (Build.VERSION.SDK_INT >= 31) {
                        try {
                            injectToTargetMethod = cls.getMethod("injectInputEventToTarget",
                                    InputEvent.class, int.class, int.class);
                        } catch (Throwable ignored) {
                            injectToTargetMethod = null;
                        }
                    }
                    return;
                }
            } catch (Throwable ignored) {
            }
        }
        throw new IllegalStateException("InputManager.injectInputEvent unavailable");
    }

    private String setTargetUidJson(String payload) {
        try {
            int uid = Integer.parseInt(payload.trim());
            targetUid = uid < 0 ? -1 : uid;
        } catch (NumberFormatException e) {
            return errJson("INVALID_ARGS", "set_target_uid requires `<uid|-1>`");
        }
        try {
            ensureInputManager();
        } catch (Throwable ignored) {
        }
        return "{\"ok\":true,\"target_uid\":" + targetUid + ",\"supported\":" + (injectToTargetMethod != null) + "}";
    }

    /** Inject one event; returns the framework's accepted/rejected result. Never recycles. */
    private boolean injectRaw(InputEvent ev, int mode) throws Exception {
        try {
            Object res;
            int uid = targetUid;
            if (uid >= 0 && injectToTargetMethod != null) {
                res = injectToTargetMethod.invoke(inputManager, ev, mode, uid);
            } else {
                res = injectInputEventMethod.invoke(inputManager, ev, mode);
            }
            return Boolean.TRUE.equals(res);
        } catch (InvocationTargetException ite) {
            Throwable c = ite.getCause();
            if (c instanceof Exception) {
                throw (Exception) c;
            }
            throw ite;
        }
    }

    private boolean injectMotion(MotionEvent ev, int mode) throws Exception {
        try {
            return injectRaw(ev, mode);
        } finally {
            ev.recycle();
        }
    }

    private MotionEvent motion(long downTime, int action, int pointerCount,
                               MotionEvent.PointerProperties[] props, MotionEvent.PointerCoords[] coords, int displayId) {
        long now = Math.max(downTime, SystemClock.uptimeMillis()); // never stamp events in the future
        int flags = displayId > 0 ? MOTION_EVENT_FLAG_NO_FOCUS_CHANGE : 0;
        MotionEvent ev = MotionEvent.obtain(downTime, now, action, pointerCount, props, coords,
                0, 0, 1.0f, 1.0f, 0, 0, InputDevice.SOURCE_TOUCHSCREEN, flags);
        applyDisplayId(ev, displayId);
        return ev;
    }

    private void cancelGesture(long downTime, int pointerCount, MotionEvent.PointerProperties[] props,
                               MotionEvent.PointerCoords[] coords, int displayId) {
        try {
            injectMotion(motion(downTime, MotionEvent.ACTION_CANCEL, pointerCount, props, coords, displayId),
                    INJECT_WAIT_FOR_FINISH);
        } catch (Throwable ignored) {
        }
    }

    private static MotionEvent.PointerProperties finger(int id) {
        MotionEvent.PointerProperties p = new MotionEvent.PointerProperties();
        p.id = id;
        p.toolType = MotionEvent.TOOL_TYPE_FINGER;
        return p;
    }

    private static MotionEvent.PointerCoords touchCoords(float x, float y, float pressure) {
        MotionEvent.PointerCoords c = new MotionEvent.PointerCoords();
        c.x = x;
        c.y = y;
        c.pressure = pressure;
        c.size = 1.0f;
        return c;
    }

    private static void parkUntil(long deadlineNanos) throws InterruptedException {
        while (true) {
            long rem = deadlineNanos - System.nanoTime();
            if (rem <= 0) {
                return;
            }
            LockSupport.parkNanos(rem);
            if (Thread.interrupted()) {
                throw new InterruptedException();
            }
        }
    }

    private static void sleepMs(long ms) throws InterruptedException {
        if (ms > 0) {
            parkUntil(System.nanoTime() + ms * 1_000_000L);
        }
    }

    // ---- P1-AH-09: display interactivity guard ----

    private Object ensurePowerService() {
        if (!powerChecked) {
            synchronized (serviceInitLock) {
                if (!powerChecked) {
                    Object svc = null;
                    try {
                        IBinder b = getServiceBinder("power");
                        if (b != null) {
                            Class<?> stub = Class.forName("android.os.IPowerManager$Stub");
                            svc = stub.getMethod("asInterface", IBinder.class).invoke(null, b);
                        }
                    } catch (Throwable ignored) {
                        svc = null;
                    }
                    powerService = svc;
                    powerChecked = true;
                }
            }
        }
        return powerService;
    }

    /** @return null when interactive/unknown, else a DISPLAY_NOT_INTERACTIVE error JSON. */
    private String interactiveGuard(int displayId) {
        if (displayId > 0 && virtualDisplays.containsKey(displayId)) {
            return null;
        }
        Object pm = ensurePowerService();
        if (pm == null) {
            return null;
        }
        Boolean interactive = null;
        try {
            Object r = pm.getClass().getMethod("isDisplayInteractive", int.class).invoke(pm, displayId);
            if (r instanceof Boolean) {
                interactive = (Boolean) r;
            }
        } catch (Throwable ignored) {
            if (displayId <= 0) {
                try {
                    Object r = pm.getClass().getMethod("isInteractive").invoke(pm);
                    if (r instanceof Boolean) {
                        interactive = (Boolean) r;
                    }
                } catch (Throwable ignored2) {
                }
            }
        }
        if (interactive != null && !interactive) {
            return errJson("DISPLAY_NOT_INTERACTIVE",
                    "Display " + displayId + " is off or not interactive; wake it before injecting input.");
        }
        return null;
    }

    private static String injectResult(boolean ok, String extraJson) {
        if (ok) {
            return "{\"ok\":true" + extraJson + "}";
        }
        return "{\"ok\":false,\"error\":\"INJECT_FAILED\",\"message\":"
                + jsonStr("InputManager.injectInputEvent rejected the event (display off, secure window, or missing permission).")
                + extraJson + "}";
    }

    // ---- keys ----

    private static final int[][] MODIFIERS = new int[][]{
        // {physical keycode, meta flags while held}
        {KeyEvent.KEYCODE_CTRL_LEFT, KeyEvent.META_CTRL_ON | KeyEvent.META_CTRL_LEFT_ON},
        {KeyEvent.KEYCODE_SHIFT_LEFT, KeyEvent.META_SHIFT_ON | KeyEvent.META_SHIFT_LEFT_ON},
        {KeyEvent.KEYCODE_ALT_LEFT, KeyEvent.META_ALT_ON | KeyEvent.META_ALT_LEFT_ON},
        {KeyEvent.KEYCODE_META_LEFT, KeyEvent.META_META_ON | KeyEvent.META_META_LEFT_ON},
    };
    private static final int[] MODIFIER_ON_MASK = new int[]{
        KeyEvent.META_CTRL_ON, KeyEvent.META_SHIFT_ON, KeyEvent.META_ALT_ON, KeyEvent.META_META_ON,
    };

    private KeyEvent keyEvent(long downTime, int action, int keycode, int repeat, int meta, int flags, int displayId) {
        KeyEvent ev = new KeyEvent(downTime, Math.max(downTime, SystemClock.uptimeMillis()), action, keycode, repeat, meta,
                KeyCharacterMap.VIRTUAL_KEYBOARD, 0, flags, InputDevice.SOURCE_KEYBOARD);
        applyDisplayId(ev, displayId);
        return ev;
    }

    private boolean sleepMsWithEpoch(long ms, long startEpoch) throws InterruptedException {
        long end = SystemClock.uptimeMillis() + ms;
        while (true) {
            if (releaseEpoch.get() != startEpoch) {
                return false;
            }
            long rem = end - SystemClock.uptimeMillis();
            if (rem <= 0L) {
                return true;
            }
            sleepMs(Math.min(rem, 15L));
        }
    }

    private boolean parkUntilWithEpoch(long targetNs, long startEpoch) throws InterruptedException {
        while (true) {
            if (releaseEpoch.get() != startEpoch) {
                return false;
            }
            long remNs = targetNs - System.nanoTime();
            if (remNs <= 0L) {
                return true;
            }
            parkUntil(System.nanoTime() + Math.min(remNs, 15_000_000L));
        }
    }

    private String injectKeyJson(String payload) throws Exception {
        String[] parts = payload.trim().split("\\s+");
        if (parts.length < 1 || parts[0].isEmpty()) {
            return errJson("INVALID_ARGS", "inject_key requires `<keycode> [metaState] [holdMs] [displayId]`");
        }
        int keycode = Integer.parseInt(parts[0]);
        int metaState = parts.length >= 2 ? Integer.parseInt(parts[1]) : 0;
        int holdMs = parts.length >= 3 ? Math.max(0, Math.min(2000, Integer.parseInt(parts[2]))) : 20;
        int displayId = parts.length >= 4 ? Integer.parseInt(parts[3]) : 0;

        ensureInputManager();
        String guard = interactiveGuard(displayId);
        if (guard != null) {
            return guard;
        }

        // P1-AH-06: wrap combos with physical modifier DOWN/UP so apps that poll modifier state see them.
        List<int[]> pressed = new ArrayList<>();
        int heldMeta = 0;
        for (int i = 0; i < MODIFIERS.length; i++) {
            if ((metaState & MODIFIER_ON_MASK[i]) != 0 && MODIFIERS[i][0] != keycode) {
                pressed.add(MODIFIERS[i]);
            }
        }
        boolean ok = true;
        long startEpoch = releaseEpoch.get();
        long keyDownTime = SystemClock.uptimeMillis();
        boolean mainDown = false;
        try {
            if (releaseEpoch.get() != startEpoch) {
                ok = false;
            } else {
                for (int[] mod : pressed) {
                    if (releaseEpoch.get() != startEpoch) {
                        ok = false;
                        break;
                    }
                    heldMeta |= mod[1];
                    ok &= injectRaw(keyEvent(keyDownTime, KeyEvent.ACTION_DOWN, mod[0], 0, heldMeta, 0, displayId),
                            INJECT_WAIT_FOR_FINISH);
                }
            }
            int fullMeta = metaState | heldMeta;
            if (ok && releaseEpoch.get() == startEpoch) {
                mainDown = true;
                ok &= injectRaw(keyEvent(keyDownTime, KeyEvent.ACTION_DOWN, keycode, 0, fullMeta, 0, displayId),
                        INJECT_WAIT_FOR_FINISH);
                if (holdMs >= 350) {
                    // P2-AH-05: long holds emit incrementing repeat counts (first one flagged as long-press).
                    long end = System.nanoTime() + holdMs * 1_000_000L;
                    if (!parkUntilWithEpoch(System.nanoTime() + 350L * 1_000_000L, startEpoch)) {
                        ok = false;
                    }
                    int repeat = 0;
                    while (ok && System.nanoTime() < end) {
                        if (releaseEpoch.get() != startEpoch) {
                            ok = false;
                            break;
                        }
                        repeat++;
                        ok &= injectRaw(keyEvent(keyDownTime, KeyEvent.ACTION_DOWN, keycode, repeat, fullMeta,
                                repeat == 1 ? KeyEvent.FLAG_LONG_PRESS : 0, displayId), INJECT_ASYNC);
                        if (!parkUntilWithEpoch(Math.min(end, System.nanoTime() + 50L * 1_000_000L), startEpoch)) {
                            ok = false;
                            break;
                        }
                    }
                } else if (holdMs > 0) {
                    if (!sleepMsWithEpoch(holdMs, startEpoch)) {
                        ok = false;
                    }
                }
                // Live upTime is stamped by keyEvent() *after* the hold sleep.
                ok &= injectRaw(keyEvent(keyDownTime, KeyEvent.ACTION_UP, keycode, 0, fullMeta, 0, displayId),
                        INJECT_WAIT_FOR_FINISH);
                mainDown = false;
            }
        } finally {
            if (mainDown) {
                try {
                    injectRaw(keyEvent(keyDownTime, KeyEvent.ACTION_UP, keycode, 0, metaState | heldMeta, 0, displayId),
                            INJECT_WAIT_FOR_FINISH);
                } catch (Throwable ignored) {
                }
            }
            for (int i = pressed.size() - 1; i >= 0; i--) {
                int[] mod = pressed.get(i);
                try {
                    heldMeta &= ~mod[1];
                    injectRaw(keyEvent(keyDownTime, KeyEvent.ACTION_UP, mod[0], 0, heldMeta, 0, displayId),
                            INJECT_WAIT_FOR_FINISH);
                } catch (Throwable ignored) {
                }
            }
        }
        return injectResult(ok, ",\"keycode\":" + keycode + ",\"meta_state\":" + metaState
                + ",\"display_id\":" + displayId);
    }

    // ---- tap ----

    private String injectTapJson(String payload) throws Exception {
        // payload: "<x> <y> [holdMs] [displayId]"
        String[] parts = payload.trim().split("\\s+");
        if (parts.length < 2 || parts[0].isEmpty()) {
            return errJson("INVALID_ARGS", "inject_tap requires `<x> <y> [holdMs] [displayId]`");
        }
        float x = Float.parseFloat(parts[0]);
        float y = Float.parseFloat(parts[1]);
        int holdMs = parts.length >= 3 ? Math.max(0, Math.min(5000, Integer.parseInt(parts[2]))) : 40;
        int displayId = parts.length >= 4 ? Integer.parseInt(parts[3]) : 0;

        ensureInputManager();
        String guard = interactiveGuard(displayId);
        if (guard != null) {
            return guard;
        }
        long startEpoch = releaseEpoch.get();
        long downTime = SystemClock.uptimeMillis();
        MotionEvent.PointerProperties[] props = new MotionEvent.PointerProperties[]{finger(0)};
        MotionEvent.PointerCoords[] coords = new MotionEvent.PointerCoords[]{touchCoords(x, y, 1.0f)};

        boolean downSent = false;
        boolean completed = false;
        boolean okDown = false;
        boolean okUp = false;
        try {
            if (releaseEpoch.get() == startEpoch) {
                downSent = true;
                okDown = injectMotion(motion(downTime, MotionEvent.ACTION_DOWN, 1, props, coords, displayId),
                        INJECT_WAIT_FOR_FINISH);
                if (!okDown) {
                    downSent = false;
                } else if (!sleepMsWithEpoch(holdMs, startEpoch)) {
                    okDown = false;
                } else {
                    coords[0].pressure = 0.0f;
                    okUp = injectMotion(motion(downTime, MotionEvent.ACTION_UP, 1, props, coords, displayId),
                            INJECT_WAIT_FOR_FINISH);
                    completed = okUp;
                }
            }
        } finally {
            if (downSent && !completed) {
                cancelGesture(downTime, 1, props, coords, displayId);
            }
        }
        return injectResult(okDown && okUp, ",\"x\":" + Math.round(x) + ",\"y\":" + Math.round(y)
                + ",\"hold_ms\":" + holdMs + ",\"display_id\":" + displayId);
    }

    private void applyDisplayId(InputEvent ev, int displayId) {
        if (displayId <= 0) {
            return;
        }
        if (!setDisplayIdChecked) {
            synchronized (serviceInitLock) {
                if (!setDisplayIdChecked) {
                    Method m = null;
                    try {
                        m = InputEvent.class.getMethod("setDisplayId", int.class);
                    } catch (Throwable ignored) {
                        m = null;
                    }
                    setDisplayIdMethod = m;
                    setDisplayIdChecked = true;
                }
            }
        }
        Method m = setDisplayIdMethod;
        if (m != null) {
            try {
                m.invoke(ev, displayId);
            } catch (Throwable ignored) {
            }
        }
    }

    // ------------------------------------------------------------------
    // Native Multi-Touch Injection (smooth non-fling drag & 2-finger pinch)
    // ------------------------------------------------------------------

    private String scrollJson() {
        ScrollRecord s = lastScroll;
        if (s == null) {
            return "";
        }
        return ",\"scroll\":{\"scroll_x\":" + s.scrollX + ",\"scroll_y\":" + s.scrollY
                + ",\"max_scroll_x\":" + s.maxScrollX + ",\"max_scroll_y\":" + s.maxScrollY
                + ",\"from_index\":" + s.fromIndex + ",\"to_index\":" + s.toIndex
                + ",\"item_count\":" + s.itemCount + ",\"package\":" + jsonStr(s.pkg) + "}";
    }

    private String injectDragJson(String payload) throws Exception {
        // payload: "<x1> <y1> <x2> <y2> [steps] [durationMs] [holdBeforeUpMs] [displayId] [holdBeforeMoveMs]"
        String[] parts = payload.trim().split("\\s+");
        if (parts.length < 4) {
            return errJson("INVALID_ARGS", "inject_drag requires `<x1> <y1> <x2> <y2> [steps] [durationMs] [holdBeforeUpMs] [displayId] [holdBeforeMoveMs]`");
        }
        float x1 = Float.parseFloat(parts[0]);
        float y1 = Float.parseFloat(parts[1]);
        float x2 = Float.parseFloat(parts[2]);
        float y2 = Float.parseFloat(parts[3]);
        int steps = parts.length >= 5 ? Math.max(2, Math.min(120, Integer.parseInt(parts[4]))) : 14;
        int durationMs = parts.length >= 6 ? Math.max(40, Math.min(10000, Integer.parseInt(parts[5]))) : 320;
        int holdBeforeUpMs = parts.length >= 7 ? Math.max(0, Math.min(2000, Integer.parseInt(parts[6]))) : 120;
        int displayId = parts.length >= 8 ? Integer.parseInt(parts[7]) : 0;
        int holdBeforeMoveMs = parts.length >= 9 ? Math.max(0, Math.min(5000, Integer.parseInt(parts[8]))) : 0;

        ensureInputManager();
        String guard = interactiveGuard(displayId);
        if (guard != null) {
            return guard;
        }
        lastScroll = null;
        long startEpoch = releaseEpoch.get();
        long downTime = SystemClock.uptimeMillis();
        MotionEvent.PointerProperties[] props = new MotionEvent.PointerProperties[]{finger(0)};
        MotionEvent.PointerCoords[] coords = new MotionEvent.PointerCoords[]{touchCoords(x1, y1, 1.0f)};

        boolean downSent = false;
        boolean completed = false;
        boolean ok = true;
        try {
            if (releaseEpoch.get() != startEpoch) {
                ok = false;
            } else {
                downSent = true;
                boolean okDown = injectMotion(motion(downTime, MotionEvent.ACTION_DOWN, 1, props, coords, displayId),
                        INJECT_WAIT_FOR_FINISH);
                if (!okDown) {
                    downSent = false;
                    ok = false;
                } else {
                    if (!sleepMsWithEpoch(holdBeforeMoveMs, startEpoch)) {
                        ok = false;
                    }
                    long stepNanos = Math.max(8L, durationMs / steps) * 1_000_000L;
                    long startNs = System.nanoTime();
                    for (int i = 1; ok && i <= steps; i++) {
                        if (!parkUntilWithEpoch(startNs + stepNanos * i, startEpoch)) {
                            ok = false;
                            break;
                        }
                        double t = (double) i / (double) steps;
                        double eased = 1.0 - Math.pow(1.0 - t, 3.0);
                        coords[0].x = (float) (x1 + (x2 - x1) * eased);
                        coords[0].y = (float) (y1 + (y2 - y1) * eased);
                        ok &= injectMotion(motion(downTime, MotionEvent.ACTION_MOVE, 1, props, coords, displayId),
                                INJECT_ASYNC);
                    }
                    if (ok && sleepMsWithEpoch(holdBeforeUpMs, startEpoch)) {
                        coords[0].pressure = 0.0f;
                        boolean okUp = injectMotion(motion(downTime, MotionEvent.ACTION_UP, 1, props, coords, displayId),
                                INJECT_WAIT_FOR_FINISH);
                        ok &= okUp;
                        completed = okUp;
                    } else {
                        ok = false;
                    }
                }
            }
        } finally {
            if (downSent && !completed) {
                cancelGesture(downTime, 1, props, coords, displayId);
            }
        }
        if (ok && eventListenerActive && lastScroll == null) {
            sleepMs(60); // give the accessibility event pipeline a moment to deliver TYPE_VIEW_SCROLLED
        }
        return injectResult(ok, ",\"steps\":" + steps + ",\"display_id\":" + displayId + scrollJson());
    }

    private String injectPinchJson(String payload) throws Exception {
        // payload: "<cx> <cy> <startR> <endR> [rotateDeg] [steps] [durationMs] [displayId]"
        // Default rotateDeg = 0.0 (horizontal 0 deg axis so vertical scrollers do not hijack the pinch).
        String[] parts = payload.trim().split("\\s+");
        if (parts.length < 4) {
            return errJson("INVALID_ARGS", "inject_pinch requires `<cx> <cy> <startR> <endR> [rotateDeg] [steps] [durationMs] [displayId]`");
        }
        double cx = Double.parseDouble(parts[0]);
        double cy = Double.parseDouble(parts[1]);
        double startR = Double.parseDouble(parts[2]);
        double endR = Double.parseDouble(parts[3]);
        double rotateDeg = parts.length >= 5 ? Double.parseDouble(parts[4]) : 0.0;
        int steps = parts.length >= 6 ? Math.max(4, Math.min(90, Integer.parseInt(parts[5]))) : 16;
        int durationMs = parts.length >= 7 ? Math.max(60, Math.min(10000, Integer.parseInt(parts[6]))) : 360;
        int displayId = parts.length >= 8 ? Integer.parseInt(parts[7]) : 0;

        ensureInputManager();
        String guard = interactiveGuard(displayId);
        if (guard != null) {
            return guard;
        }
        long startEpoch = releaseEpoch.get();
        long downTime = SystemClock.uptimeMillis();
        MotionEvent.PointerProperties[] props1 = new MotionEvent.PointerProperties[]{finger(0)};
        MotionEvent.PointerCoords[] coords1 = new MotionEvent.PointerCoords[]{
            touchCoords((float) (cx - startR), (float) cy, 1.0f)
        };
        MotionEvent.PointerProperties[] props2 = new MotionEvent.PointerProperties[]{finger(0), finger(1)};
        MotionEvent.PointerCoords[] coords2 = new MotionEvent.PointerCoords[]{
            touchCoords((float) (cx - startR), (float) cy, 1.0f),
            touchCoords((float) (cx + startR), (float) cy, 1.0f)
        };

        int fingersDown = 0;
        boolean completed = false;
        boolean ok = true;
        try {
            if (releaseEpoch.get() != startEpoch) {
                ok = false;
            } else {
                fingersDown = 1;
                boolean okD1 = injectMotion(motion(downTime, MotionEvent.ACTION_DOWN, 1, props1, coords1, displayId),
                        INJECT_WAIT_FOR_FINISH);
                if (!okD1) {
                    fingersDown = 0;
                    ok = false;
                } else if (releaseEpoch.get() != startEpoch) {
                    ok = false;
                } else {
                    int ptr2Down = MotionEvent.ACTION_POINTER_DOWN | (1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT);
                    fingersDown = 2;
                    boolean okD2 = injectMotion(motion(downTime, ptr2Down, 2, props2, coords2, displayId),
                            INJECT_WAIT_FOR_FINISH);
                    if (!okD2) {
                        ok = false;
                    } else {
                        long stepNanos = Math.max(8L, durationMs / steps) * 1_000_000L;
                        long startNs = System.nanoTime();
                        double radTotal = Math.toRadians(rotateDeg);
                        for (int i = 1; ok && i <= steps; i++) {
                            if (!parkUntilWithEpoch(startNs + stepNanos * i, startEpoch)) {
                                ok = false;
                                break;
                            }
                            double t = (double) i / (double) steps;
                            double r = startR + (endR - startR) * t;
                            double angle = radTotal * t;
                            double dx = r * Math.cos(angle);
                            double dy = r * Math.sin(angle);
                            coords2[0].x = (float) (cx - dx);
                            coords2[0].y = (float) (cy - dy);
                            coords2[1].x = (float) (cx + dx);
                            coords2[1].y = (float) (cy + dy);
                            ok &= injectMotion(motion(downTime, MotionEvent.ACTION_MOVE, 2, props2, coords2, displayId),
                                    INJECT_ASYNC);
                        }
                        if (ok && releaseEpoch.get() == startEpoch) {
                            // Finger 2 pointer up (pressure released), then finger 1 up.
                            int ptr2Up = MotionEvent.ACTION_POINTER_UP | (1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT);
                            coords2[1].pressure = 0.0f;
                            boolean okU2 = injectMotion(motion(downTime, ptr2Up, 2, props2, coords2, displayId),
                                    INJECT_WAIT_FOR_FINISH);
                            ok &= okU2;
                            if (okU2) {
                                fingersDown = 1;
                            }
                            coords1[0].x = coords2[0].x;
                            coords1[0].y = coords2[0].y;
                            coords1[0].pressure = 0.0f;
                            boolean okU1 = injectMotion(motion(downTime, MotionEvent.ACTION_UP, 1, props1, coords1, displayId),
                                    INJECT_WAIT_FOR_FINISH);
                            ok &= okU1;
                            completed = okU1;
                        } else {
                            ok = false;
                        }
                    }
                }
            }
        } finally {
            if (fingersDown > 0 && !completed) {
                if (fingersDown >= 2) {
                    cancelGesture(downTime, 2, props2, coords2, displayId);
                } else {
                    cancelGesture(downTime, 1, props1, coords1, displayId);
                }
            }
        }
        return injectResult(ok, ",\"steps\":" + steps + ",\"display_id\":" + displayId);
    }

    // ------------------------------------------------------------------
    // Clean-Room Headless VirtualDisplay (API 29+, non-secure, display-0 isolated)
    // ------------------------------------------------------------------

    private Context createShellContext() throws Exception {
        Context existing = cachedShellContext;
        if (existing != null) {
            return existing;
        }
        synchronized (serviceInitLock) {
            existing = cachedShellContext;
            if (existing != null) {
                return existing;
            }
            Class<?> atCls = Class.forName("android.app.ActivityThread");
            Object thread = atCls.getMethod("currentActivityThread").invoke(null);
            if (thread == null) {
                thread = atCls.getMethod("systemMain").invoke(null);
            }
            if (Build.VERSION.SDK_INT >= 31) {
                // Some OEM builds (Samsung) leave ActivityThread.mConfigurationController null in app_process.
                try {
                    Field f = atCls.getDeclaredField("mConfigurationController");
                    f.setAccessible(true);
                    if (f.get(thread) == null) {
                        Class<?> cc = Class.forName("android.app.ConfigurationController");
                        Class<?> internal = Class.forName("android.app.ActivityThreadInternal");
                        Constructor<?> ccCtor = cc.getDeclaredConstructor(internal);
                        ccCtor.setAccessible(true);
                        f.set(thread, ccCtor.newInstance(thread));
                    }
                } catch (Throwable ignored) {
                }
            }
            Context sys = (Context) atCls.getMethod("getSystemContext").invoke(thread);
            Context created = Build.VERSION.SDK_INT >= 31 ? new ShellContext31(sys) : new ShellContext(sys);
            cachedShellContext = created;
            return created;
        }
    }

    private void hideImeOnDisplay(int displayId) {
        try {
            IBinder wmBinder = getServiceBinder("window");
            Class<?> iwmStub = Class.forName("android.view.IWindowManager$Stub");
            Object iwm = iwmStub.getMethod("asInterface", IBinder.class).invoke(null, wmBinder);
            try {
                iwm.getClass().getMethod("setDisplayImePolicy", int.class, int.class).invoke(iwm, displayId, 2);
                return;
            } catch (Throwable ignored) {
            }
            // API 29-30 fallback.
            iwm.getClass().getMethod("setShouldShowIme", int.class, boolean.class).invoke(iwm, displayId, false);
        } catch (Throwable ignored) {
        }
    }

    /**
     * Returns candidate DisplayManager instances in priority order:
     * 1. Shell-context-bound DisplayManager(Context) (preserves com.android.shell opPackageName on Android 9-16)
     * 2. Public Context.getSystemService(DisplayManager.class) / DISPLAY_SERVICE (Android 16/17 safe if ctor is restricted)
     */
    private static List<DisplayManager> obtainDisplayManagers(Context shellCtx) {
        List<DisplayManager> candidates = new ArrayList<>(2);
        try {
            Constructor<DisplayManager> dmCtor = DisplayManager.class.getDeclaredConstructor(Context.class);
            dmCtor.setAccessible(true);
            DisplayManager dm = dmCtor.newInstance(shellCtx);
            if (dm != null) {
                candidates.add(dm);
            }
        } catch (Throwable ignored) {
        }
        try {
            DisplayManager svc = shellCtx.getSystemService(DisplayManager.class);
            if (svc == null) {
                Object raw = shellCtx.getSystemService(Context.DISPLAY_SERVICE);
                if (raw instanceof DisplayManager) {
                    svc = (DisplayManager) raw;
                }
            }
            if (svc != null && !candidates.contains(svc)) {
                candidates.add(svc);
            }
        } catch (Throwable ignored) {
        }
        return candidates;
    }

    private static VirtualDisplay createVirtualDisplayViaConfig(
            Context shellCtx, List<DisplayManager> managers,
            String name, int width, int height, int dpi, Surface surface, int flags, int mirrorDisplayId)
            throws Throwable {
        Class<?> vdcBuilderCls = Class.forName("android.hardware.display.VirtualDisplayConfig$Builder");
        Object builder = vdcBuilderCls
                .getConstructor(String.class, int.class, int.class, int.class)
                .newInstance(name, width, height, dpi);
        vdcBuilderCls.getMethod("setFlags", int.class).invoke(builder, flags);
        vdcBuilderCls.getMethod("setSurface", Surface.class).invoke(builder, surface);
        if (mirrorDisplayId >= 0) {
            try {
                vdcBuilderCls.getMethod("setDisplayIdToMirror", int.class).invoke(builder, mirrorDisplayId);
            } catch (Throwable t) {
                if (mirrorDisplayId > 0) {
                    throw t;
                }
            }
        }
        Object vdc = vdcBuilderCls.getMethod("build").invoke(builder);
        Class<?> vdcCls = Class.forName("android.hardware.display.VirtualDisplayConfig");
        Method createWithConfig = DisplayManager.class.getMethod("createVirtualDisplay", vdcCls);

        Throwable lastErr = null;
        for (DisplayManager dm : managers) {
            try {
                VirtualDisplay vd = (VirtualDisplay) createWithConfig.invoke(dm, vdc);
                if (vd != null) {
                    return vd;
                }
            } catch (Throwable t) {
                lastErr = unwrap(t);
            }
        }
        // Fallback: DisplayManagerGlobal.getInstance().createVirtualDisplay(Context, MediaProjection, VirtualDisplayConfig, ...)
        try {
            Class<?> dmgCls = Class.forName("android.hardware.display.DisplayManagerGlobal");
            Object dmg = dmgCls.getMethod("getInstance").invoke(null);
            if (dmg != null) {
                for (Method m : dmgCls.getMethods()) {
                    if (!"createVirtualDisplay".equals(m.getName())) {
                        continue;
                    }
                    Class<?>[] pts = m.getParameterTypes();
                    if (pts.length >= 3 && pts[0] == Context.class && pts[2] == vdcCls) {
                        Object[] args = new Object[pts.length];
                        args[0] = shellCtx;
                        args[2] = vdc;
                        try {
                            Object res = m.invoke(dmg, args);
                            if (res instanceof VirtualDisplay) {
                                return (VirtualDisplay) res;
                            }
                        } catch (Throwable t) {
                            lastErr = unwrap(t);
                        }
                    }
                }
            }
        } catch (Throwable t) {
            if (lastErr == null) {
                lastErr = unwrap(t);
            }
        }
        if (lastErr != null) {
            throw lastErr;
        }
        return null;
    }

    private static VirtualDisplay createVirtualDisplayLegacy(
            List<DisplayManager> managers,
            String name, int width, int height, int dpi, Surface surface, int flags) throws Throwable {
        Throwable lastErr = null;
        for (DisplayManager dm : managers) {
            try {
                VirtualDisplay vd = dm.createVirtualDisplay(name, width, height, dpi, surface, flags);
                if (vd != null) {
                    return vd;
                }
            } catch (Throwable t) {
                lastErr = unwrap(t);
            }
        }
        if (lastErr != null) {
            throw lastErr;
        }
        return null;
    }

    /**
     * Android 10-17 safe VirtualDisplay creation:
     * - API 34+: prefers VirtualDisplayConfig.Builder (both headless and mirror, display 0 and secondary)
     * - Falls back to DisplayManager.createVirtualDisplay(String, int, int, int, Surface, int) when mirrorDisplayId <= 0
     */
    private static VirtualDisplay createVirtualDisplayCompat(
            Context shellCtx, String name, int width, int height, int dpi, Surface surface, int flags, int mirrorDisplayId)
            throws Throwable {
        List<DisplayManager> managers = obtainDisplayManagers(shellCtx);
        Throwable firstErr = null;
        if (Build.VERSION.SDK_INT >= 34) {
            try {
                VirtualDisplay vd = createVirtualDisplayViaConfig(
                        shellCtx, managers, name, width, height, dpi, surface, flags, mirrorDisplayId);
                if (vd != null) {
                    return vd;
                }
            } catch (Throwable t) {
                firstErr = unwrap(t);
            }
        }
        if (mirrorDisplayId <= 0) {
            try {
                VirtualDisplay vd = createVirtualDisplayLegacy(managers, name, width, height, dpi, surface, flags);
                if (vd != null) {
                    return vd;
                }
            } catch (Throwable t) {
                if (firstErr == null) {
                    firstErr = unwrap(t);
                }
            }
        }
        if (firstErr != null) {
            throw firstErr;
        }
        return null;
    }

    private String vdisplayCreateJson(String payload) throws Exception {
        if (Build.VERSION.SDK_INT < 29) {
            return errJson("VDISPLAY_UNSUPPORTED", "Headless VirtualDisplay requires Android 10 (API 29) or higher.");
        }
        int width = 1080;
        int height = 1920;
        int dpi = 320;
        boolean desktopMode = false;
        String vdName = "agent-android-vd";
        String trimmed = payload == null ? "" : payload.trim();
        if (trimmed.startsWith("{")) {
            JSONObject obj = new JSONObject(trimmed);
            width = obj.optInt("width", width);
            height = obj.optInt("height", height);
            dpi = obj.optInt("dpi", dpi);
            desktopMode = obj.optBoolean("desktop_mode", obj.optBoolean("desktopMode", false));
            String n = obj.optString("name", "").trim();
            if (!n.isEmpty()) {
                vdName = n;
            }
        } else if (!trimmed.isEmpty()) {
            String[] parts = trimmed.split("\\s+");
            if (parts.length >= 1 && !parts[0].isEmpty()) {
                width = Integer.parseInt(parts[0]);
            }
            if (parts.length >= 2) {
                height = Integer.parseInt(parts[1]);
            }
            if (parts.length >= 3) {
                dpi = Integer.parseInt(parts[2]);
            }
            if (parts.length >= 4) {
                String f = parts[3].toLowerCase(Locale.ROOT);
                desktopMode = "1".equals(f) || "true".equals(f) || "desktop".equals(f) || "desktop_mode=1".equals(f)
                        || "desktop_mode=true".equals(f);
            }
        }
        if (width < 64 || height < 64 || dpi < 72) {
            return errJson("INVALID_ARGS", "vdisplay_create requires width>=64, height>=64, dpi>=72.");
        }
        if (virtualDisplays.size() >= 4) {
            return errJson("VDISPLAY_LIMIT", "Maximum 4 concurrent virtual displays allowed.");
        }

        Context shellCtx = createShellContext();
        ImageReader reader = ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, 2);
        VirtualDisplay vd = null;
        int appliedFlags = 0;
        try {
            // Non-secure flags only (FLAG_SECURE is strictly preserved by Android).
            int publicFlags = DisplayManager.VIRTUAL_DISPLAY_FLAG_PUBLIC
                    | DisplayManager.VIRTUAL_DISPLAY_FLAG_OWN_CONTENT_ONLY;
            int baseFlags = publicFlags
                    | (1 << 6)  // SUPPORTS_TOUCH
                    | (1 << 7)  // ROTATES_WITH_CONTENT
                    | (1 << 8); // DESTROY_CONTENT_ON_REMOVAL
            int api33Flags = baseFlags
                    | (1 << 10) // TRUSTED
                    | (1 << 11) // OWN_DISPLAY_GROUP
                    | (1 << 12) // ALWAYS_UNLOCKED
                    | (1 << 13); // TOUCH_FEEDBACK_DISABLED
            int api34CoreFlags = api33Flags
                    | (1 << 14) // OWN_FOCUS
                    | (1 << 16); // STEAL_TOP_FOCUS_DISABLED (never steals focus from display 0)
            int api34GroupFlags = api34CoreFlags
                    | (1 << 15); // DEVICE_DISPLAY_GROUP (API 34+)

            List<Integer> tiers = new ArrayList<>(6);
            if (Build.VERSION.SDK_INT >= 34) {
                if (desktopMode) {
                    // Android 17+ ALLOWS_CONTENT_MODE_SWITCH (1<<17) requires omitting OWN_CONTENT_ONLY
                    // and SHOULD_SHOW_SYSTEM_DECORATIONS (1<<9).
                    int desktopFlags = (api34GroupFlags & ~DisplayManager.VIRTUAL_DISPLAY_FLAG_OWN_CONTENT_ONLY
                            & ~(1 << 9))
                            | (1 << 17); // ALLOWS_CONTENT_MODE_SWITCH
                    tiers.add(desktopFlags);
                }
                tiers.add(api34GroupFlags);
                tiers.add(api34CoreFlags);
                tiers.add(api33Flags);
                tiers.add(baseFlags);
                tiers.add(publicFlags);
            } else if (Build.VERSION.SDK_INT >= 33) {
                tiers.add(api33Flags);
                tiers.add(baseFlags);
                tiers.add(publicFlags);
            } else {
                tiers.add(baseFlags);
                tiers.add(publicFlags);
            }

            Throwable lastErr = null;
            for (int f : tiers) {
                try {
                    vd = createVirtualDisplayCompat(
                            shellCtx, vdName, width, height, dpi, reader.getSurface(), f, -1);
                    if (vd != null) {
                        appliedFlags = f;
                        break;
                    }
                } catch (Throwable t) {
                    Throwable root = unwrap(t);
                    lastErr = root;
                    if (!(root instanceof SecurityException)) {
                        throw root;
                    }
                }
            }
            if (vd == null && lastErr != null) {
                throw lastErr;
            }
            if (vd == null || vd.getDisplay() == null) {
                if (vd != null) {
                    try {
                        vd.release();
                    } catch (Throwable ignored) {
                    }
                }
                reader.close();
                return errJson("VDISPLAY_CREATE_FAILED", "DisplayManager.createVirtualDisplay returned null.");
            }
            int displayId = vd.getDisplay().getDisplayId();

            // Keep soft IME off display 0 when automating on this virtual display.
            hideImeOnDisplay(displayId);
            // Android 17 Dozing regression guard: pulse userActivity on the newly created display so it
            // wakes out of Dozing and renders frames without mutating global power settings.
            boolean woke = pulseUserActivity(displayId);

            int isolationMask = (1 << 10) | (1 << 14) | (1 << 16);
            boolean focusIsolated = (appliedFlags & isolationMask) == isolationMask;

            virtualDisplays.put(displayId,
                    new VirtualDisplayEntry(vd, reader, displayId, width, height, dpi, appliedFlags));
            return "{\"ok\":true,\"display_id\":" + displayId + ",\"width\":" + width + ",\"height\":" + height
                    + ",\"dpi\":" + dpi + ",\"display_flags\":" + appliedFlags
                    + ",\"focus_isolated\":" + focusIsolated + ",\"desktop_mode\":" + desktopMode
                    + ",\"user_activity_pulsed\":" + woke + "}";
        } catch (Throwable t) {
            if (vd != null) {
                try {
                    vd.release();
                } catch (Throwable ignored) {
                }
            }
            try {
                reader.close();
            } catch (Throwable ignored) {
            }
            if (t instanceof Exception) {
                throw (Exception) t;
            }
            throw new RuntimeException(t);
        }
    }

    /** Swap ImageReader safely when a VirtualDisplay rotates or is explicitly resized. */
    private boolean swapVirtualDisplayReaderLocked(VirtualDisplayEntry entry, int newW, int newH, int newDpi,
                                                   boolean callDisplayResize) {
        if (newW < 64 || newH < 64) {
            return false;
        }
        ImageReader nextReader = ImageReader.newInstance(newW, newH, PixelFormat.RGBA_8888, 2);
        ImageReader oldReader = entry.reader;
        try {
            if (callDisplayResize) {
                entry.display.resize(newW, newH, newDpi > 0 ? newDpi : entry.dpi);
            }
            entry.display.setSurface(nextReader.getSurface());
            entry.reader = nextReader;
            entry.width = newW;
            entry.height = newH;
            if (newDpi > 0) {
                entry.dpi = newDpi;
            }
            entry.clearCachedPng();
            displayRectCache.remove(entry.displayId);
        } catch (Throwable t) {
            try {
                nextReader.close();
            } catch (Throwable ignored) {
            }
            return false;
        }
        if (oldReader != null && oldReader != nextReader) {
            try {
                oldReader.close();
            } catch (Throwable ignored) {
            }
        }
        return true;
    }

    private String vdisplayResizeJson(String payload) {
        if (Build.VERSION.SDK_INT < 29) {
            return errJson("VDISPLAY_UNSUPPORTED", "Headless VirtualDisplay requires Android 10 (API 29) or higher.");
        }
        if (payload == null || payload.trim().isEmpty()) {
            return errJson("INVALID_ARGS", "Usage: vdisplay_resize <displayId> <width> <height> [dpi]");
        }
        String[] parts = payload.trim().split("\\s+");
        if (parts.length < 3) {
            return errJson("INVALID_ARGS", "Usage: vdisplay_resize <displayId> <width> <height> [dpi]");
        }
        int displayId;
        int width;
        int height;
        int dpi;
        try {
            displayId = Integer.parseInt(parts[0]);
            width = Integer.parseInt(parts[1]);
            height = Integer.parseInt(parts[2]);
            dpi = parts.length >= 4 ? Integer.parseInt(parts[3]) : -1;
        } catch (NumberFormatException e) {
            return errJson("INVALID_ARGS", "vdisplay_resize arguments must be integers");
        }
        if (width < 64 || height < 64 || (dpi != -1 && dpi < 72)) {
            return errJson("INVALID_ARGS", "vdisplay_resize requires width>=64, height>=64, dpi>=72");
        }
        VirtualDisplayEntry entry = virtualDisplays.get(displayId);
        if (entry == null) {
            return errJson("VDISPLAY_NOT_FOUND", "Unknown virtual display_id: " + displayId);
        }
        boolean ok;
        synchronized (entry.lock) {
            ok = swapVirtualDisplayReaderLocked(entry, width, height, dpi, true);
        }
        if (!ok) {
            return errJson("VDISPLAY_RESIZE_FAILED", "Failed to resize virtual display " + displayId);
        }
        pulseUserActivity(displayId);
        return "{\"ok\":true,\"display_id\":" + displayId + ",\"width\":" + entry.width
                + ",\"height\":" + entry.height + ",\"dpi\":" + entry.dpi + "}";
    }

    private Integer parseDisplayIdArg(String payload) {
        if (payload == null) {
            return null;
        }
        String trimmed = payload.trim();
        if (trimmed.isEmpty()) {
            return null;
        }
        String[] parts = trimmed.split("\\s+");
        try {
            int id = Integer.parseInt(parts[0]);
            return id >= 0 ? id : null;
        } catch (NumberFormatException ignored) {
            return null;
        }
    }

    private String vdisplayListJson() {
        StringBuilder sb = new StringBuilder();
        sb.append("{\"ok\":true,\"displays\":[");
        int i = 0;
        for (VirtualDisplayEntry entry : virtualDisplays.values()) {
            if (i++ > 0) {
                sb.append(',');
            }
            sb.append("{\"display_id\":").append(entry.displayId)
              .append(",\"width\":").append(entry.width)
              .append(",\"height\":").append(entry.height).append('}');
        }
        sb.append("]}");
        return sb.toString();
    }

    private String vdisplayCaptureJson(String payload) throws Exception {
        Integer parsedId = parseDisplayIdArg(payload);
        if (parsedId == null) {
            return errJson("INVALID_ARGS", "vdisplay_capture requires a non-negative `<displayId>`");
        }
        int displayId = parsedId;
        VirtualDisplayEntry entry = virtualDisplays.get(displayId);
        if (entry == null) {
            return errJson("VDISPLAY_NOT_FOUND", "Unknown virtual display_id: " + displayId);
        }
        synchronized (entry.lock) {
            // Handle app-driven rotation / geometry change safely before acquiring from ImageReader.
            Object info = queryDisplayInfo(displayId);
            if (info != null) {
                int liveW = intField(info, "logicalWidth", 0);
                int liveH = intField(info, "logicalHeight", 0);
                if (liveW >= 64 && liveH >= 64 && (liveW != entry.width || liveH != entry.height)) {
                    swapVirtualDisplayReaderLocked(entry, liveW, liveH, entry.dpi, false);
                }
            }
            Image img = entry.reader.acquireLatestImage();
            boolean cached = false;
            if (img == null) {
                String cachedPng = entry.lastPngBase64;
                if (cachedPng != null) {
                    // Static content produces no new frame: serve the last rendered PNG.
                    return captureJson(entry, cachedPng, true);
                }
                // P0-AH-02: freshly created/rotated display may not have rendered yet; pulse & poll up to 500ms.
                pulseUserActivity(displayId);
                long deadline = SystemClock.uptimeMillis() + 500L;
                while (img == null && SystemClock.uptimeMillis() < deadline) {
                    Thread.sleep(25);
                    img = entry.reader.acquireLatestImage();
                }
                if (img == null) {
                    return errJson("VDISPLAY_NO_FRAME", "No frame available yet on virtual display " + displayId);
                }
            }
            Bitmap bmp = null;
            Bitmap cropped = null;
            try {
                int imgW = img.getWidth();
                int imgH = img.getHeight();
                if (imgW <= 0 || imgH <= 0) {
                    imgW = entry.width;
                    imgH = entry.height;
                }
                Image.Plane plane = img.getPlanes()[0];
                ByteBuffer buf = plane.getBuffer();
                int pixelStride = plane.getPixelStride();
                int rowStride = plane.getRowStride();
                int strideWidth = pixelStride > 0 ? (rowStride / pixelStride) : imgW;
                if (strideWidth < imgW) {
                    strideWidth = imgW;
                }
                long neededBytes = (long) rowStride * Math.max(0, imgH - 1) + (long) imgW * Math.max(1, pixelStride);
                if (buf.remaining() < neededBytes) {
                    // Mid-rotation buffer/stride mismatch: rebuild ImageReader to match live geometry and fail cleanly.
                    swapVirtualDisplayReaderLocked(entry, imgW, imgH, entry.dpi, false);
                    return errJson("VDISPLAY_GEOMETRY_CHANGED",
                            "Virtual display " + displayId + " buffer geometry changed mid-capture; retry.");
                }
                bmp = Bitmap.createBitmap(strideWidth, imgH, Bitmap.Config.ARGB_8888);
                bmp.copyPixelsFromBuffer(buf);
                cropped = (bmp.getWidth() == imgW && bmp.getHeight() == imgH)
                        ? bmp
                        : Bitmap.createBitmap(bmp, 0, 0, imgW, imgH);
                // P2-AH-04: stream PNG straight into a Base64 encoder (no intermediate raw byte[] + String copy).
                ByteArrayOutputStream baos = new ByteArrayOutputStream(64 * 1024);
                try (Base64OutputStream b64s = new Base64OutputStream(baos, Base64.NO_WRAP)) {
                    cropped.compress(Bitmap.CompressFormat.PNG, 100, b64s);
                }
                String b64 = new String(baos.toByteArray(), StandardCharsets.US_ASCII);
                entry.width = imgW;
                entry.height = imgH;
                if (b64.length() <= MAX_VDISPLAY_CACHED_PNG_CHARS) {
                    entry.lastPngBase64 = b64;
                    entry.lastPngAtMs = SystemClock.uptimeMillis();
                } else {
                    entry.clearCachedPng();
                }
                return captureJson(entry, b64, cached);
            } finally {
                if (cropped != null && cropped != bmp) {
                    cropped.recycle();
                }
                if (bmp != null) {
                    bmp.recycle();
                }
                img.close();
            }
        }
    }

    private static String captureJson(VirtualDisplayEntry entry, String b64, boolean cached) {
        return "{\"ok\":true,\"display_id\":" + entry.displayId + ",\"width\":" + entry.width
                + ",\"height\":" + entry.height + ",\"cached\":" + cached
                + ",\"png_base64\":" + jsonStr(b64) + "}";
    }

    private static final class DisplayTaskOpResult {
        final int count;
        final int failed;
        final String errorMessage;

        DisplayTaskOpResult(int count, int failed, String errorMessage) {
            this.count = count;
            this.failed = failed;
            this.errorMessage = errorMessage;
        }
    }

    private String vdisplayHandoffJson(String payload) throws Exception {
        Integer parsedId = parseDisplayIdArg(payload);
        if (parsedId == null) {
            return errJson("INVALID_ARGS", "vdisplay_handoff requires a non-negative `<displayId>`");
        }
        int displayId = parsedId;
        DisplayTaskOpResult res = moveOrRemoveDisplayTasks(displayId, true);
        if (res.failed > 0 || res.errorMessage != null) {
            String msg = res.errorMessage != null
                    ? res.errorMessage
                    : "Failed to move one or more tasks from display " + displayId;
            return "{\"ok\":false,\"error\":\"TASK_MOVE_FAILED\",\"message\":" + jsonStr(msg)
                    + ",\"display_id\":" + displayId + ",\"moved_tasks\":" + res.count + "}";
        }
        return "{\"ok\":true,\"display_id\":" + displayId + ",\"moved_tasks\":" + res.count + "}";
    }

    private String vdisplayDestroyJson(String payload) throws Exception {
        Integer parsedId = parseDisplayIdArg(payload);
        if (parsedId == null) {
            return errJson("INVALID_ARGS", "vdisplay_destroy requires a non-negative `<displayId>`");
        }
        int displayId = parsedId;
        DisplayTaskOpResult res = destroyVirtualDisplayInternal(displayId);
        if (res.failed > 0 || res.errorMessage != null) {
            String msg = res.errorMessage != null
                    ? res.errorMessage
                    : "Failed to remove one or more tasks from display " + displayId;
            return "{\"ok\":false,\"error\":\"TASK_MOVE_FAILED\",\"message\":" + jsonStr(msg)
                    + ",\"display_id\":" + displayId + ",\"removed_tasks\":" + res.count
                    + ",\"moved_tasks\":" + res.count + "}";
        }
        return "{\"ok\":true,\"display_id\":" + displayId + ",\"removed_tasks\":" + res.count + "}";
    }

    private DisplayTaskOpResult destroyVirtualDisplayInternal(int displayId) {
        DisplayTaskOpResult res = moveOrRemoveDisplayTasks(displayId, false);
        VirtualDisplayEntry entry = virtualDisplays.remove(displayId);
        if (entry != null) {
            synchronized (entry.lock) {
                entry.clearCachedPng();
                try {
                    entry.display.release();
                } catch (Throwable ignored) {
                }
                ImageReader r = entry.reader;
                if (r != null) {
                    try {
                        r.close();
                    } catch (Throwable ignored) {
                    }
                }
            }
        }
        return res;
    }

    private Object activityTaskManager() throws Exception {
        IBinder atmBinder = getServiceBinder("activity_task");
        if (atmBinder == null) {
            return null;
        }
        Class<?> iatmStub = Class.forName("android.app.IActivityTaskManager$Stub");
        return iatmStub.getMethod("asInterface", IBinder.class).invoke(null, atmBinder);
    }

    /** WindowConfiguration activity type of a RootTaskInfo, or -1 when it cannot be read. */
    private static int taskActivityType(Object taskInfo) {
        try {
            Object cfg = taskInfo.getClass().getField("configuration").get(taskInfo);
            Object wc = cfg.getClass().getField("windowConfiguration").get(cfg);
            return (Integer) wc.getClass().getMethod("getActivityType").invoke(wc);
        } catch (Throwable ignored) {
            return -1;
        }
    }

    private List<Object> standardRootTasks(Object atm, int displayId) throws Exception {
        List<Object> out = new ArrayList<>();
        Method getTasks = atm.getClass().getMethod("getAllRootTaskInfosOnDisplay", int.class);
        Object listObj = getTasks.invoke(atm, displayId);
        if (listObj instanceof List) {
            for (Object taskInfo : (List<?>) listObj) {
                int type = taskActivityType(taskInfo);
                if (type == -1 || type == 1) { // ACTIVITY_TYPE_STANDARD only (skip home/recents/assistant)
                    out.add(taskInfo);
                }
            }
        }
        return out;
    }

    private DisplayTaskOpResult moveOrRemoveDisplayTasks(int displayId, boolean moveToMain) {
        int count = 0;
        int failed = 0;
        StringBuilder err = new StringBuilder();
        try {
            Object atm = activityTaskManager();
            if (atm == null) {
                return new DisplayTaskOpResult(0, 1, "activity_task service unavailable");
            }
            List<Object> tasks = standardRootTasks(atm, displayId);
            for (Object taskInfo : tasks) {
                int taskId = -1;
                try {
                    taskId = taskInfo.getClass().getField("taskId").getInt(taskInfo);
                    if (moveToMain) {
                        atm.getClass().getMethod("moveRootTaskToDisplay", int.class, int.class)
                                .invoke(atm, taskId, 0);
                        try {
                            atm.getClass().getMethod("setFocusedRootTask", int.class).invoke(atm, taskId);
                        } catch (Throwable ignored) {
                        }
                    } else {
                        Object removed = atm.getClass().getMethod("removeTask", int.class).invoke(atm, taskId);
                        if (removed instanceof Boolean && !((Boolean) removed)) {
                            failed++;
                            if (err.length() > 0) {
                                err.append("; ");
                            }
                            err.append("removeTask returned false for task ").append(taskId);
                            continue;
                        }
                    }
                    count++;
                } catch (Throwable t) {
                    Throwable root = unwrap(t);
                    failed++;
                    if (err.length() > 0) {
                        err.append("; ");
                    }
                    err.append("task ").append(taskId).append(": ").append(root.getClass().getSimpleName());
                    if (root.getMessage() != null && !root.getMessage().isEmpty()) {
                        err.append(": ").append(root.getMessage());
                    }
                }
            }
        } catch (Throwable t) {
            Throwable root = unwrap(t);
            failed++;
            if (err.length() > 0) {
                err.append("; ");
            }
            err.append(root.getClass().getSimpleName());
            if (root.getMessage() != null && !root.getMessage().isEmpty()) {
                err.append(": ").append(root.getMessage());
            }
        }
        return new DisplayTaskOpResult(count, failed, err.length() > 0 ? err.toString() : null);
    }

    private static Method findMethod(Class<?> cls, String name, int paramCount) {
        for (Method m : cls.getMethods()) {
            if (m.getName().equals(name) && m.getParameterTypes().length == paramCount) {
                return m;
            }
        }
        return null;
    }

    /** P1-AH-08: non-destructive park (hide + send to back) via WindowContainerTransaction; `<id> [0]` un-parks. */
    private String vdisplayParkJson(String payload) throws Exception {
        Integer parsedId = parseDisplayIdArg(payload);
        if (parsedId == null) {
            return errJson("INVALID_ARGS", "vdisplay_park requires `<displayId> [hide=1|0]`");
        }
        int displayId = parsedId;
        String[] parts = payload.trim().split("\\s+");
        boolean hide = !(parts.length >= 2 && "0".equals(parts[1]));
        Object atm = activityTaskManager();
        if (atm == null) {
            return errJson("VDISPLAY_PARK_UNSUPPORTED", "activity_task service unavailable.");
        }
        int parked = 0;
        try {
            Class<?> wctCls = Class.forName("android.window.WindowContainerTransaction");
            Object wct = wctCls.getDeclaredConstructor().newInstance();
            Method setHidden = findMethod(wctCls, "setHidden", 2);
            Method reorder = findMethod(wctCls, "reorder", 2);
            if (setHidden == null) {
                return errJson("VDISPLAY_PARK_UNSUPPORTED", "WindowContainerTransaction.setHidden unavailable.");
            }
            for (Object taskInfo : standardRootTasks(atm, displayId)) {
                Object token = taskInfo.getClass().getField("token").get(taskInfo);
                if (token == null) {
                    continue;
                }
                setHidden.invoke(wct, token, hide);
                if (hide && reorder != null) {
                    reorder.invoke(wct, token, false);
                }
                parked++;
            }
            if (parked > 0) {
                Object woc = atm.getClass().getMethod("getWindowOrganizerController").invoke(atm);
                Method apply = findMethod(woc.getClass(), "applyTransaction", 1);
                if (apply == null) {
                    return errJson("VDISPLAY_PARK_UNSUPPORTED", "IWindowOrganizerController.applyTransaction unavailable.");
                }
                apply.invoke(woc, wct);
            }
        } catch (InvocationTargetException ite) {
            throw ite;
        } catch (ClassNotFoundException | NoSuchMethodException | NoSuchFieldException e) {
            return errJson("VDISPLAY_PARK_UNSUPPORTED", String.valueOf(e));
        }
        return "{\"ok\":true,\"display_id\":" + displayId + ",\"parked_tasks\":" + parked + ",\"hidden\":" + hide + "}";
    }

    // ------------------------------------------------------------------
    // Zero-APK ACTION_SET_TEXT / SET_PROGRESS / IME_ENTER
    // ------------------------------------------------------------------

    private static final class TextOpts {
        int displayId = -1;
        boolean clear = true;
        int maxLen = 0;
        boolean hasPoint;
        int x;
        int y;
    }

    private String setTextLegacyJson(String text) throws Exception {
        return runAxBounded(AX_DEFAULT_TIMEOUT_MS, () -> setTextCore(new TextOpts(), text), "set_text");
    }

    /** JSON payload: {"text":..,"x":..,"y":..,"display_id":..,"clear":bool,"max_text_length":..}. */
    private String setTextJsonCommand(String payload, boolean requirePoint) throws Exception {
        JSONObject o = new JSONObject(payload);
        TextOpts opts = new TextOpts();
        final String text = o.optString("text", "");
        opts.displayId = o.optInt("display_id", -1);
        opts.clear = o.optBoolean("clear", true);
        opts.maxLen = Math.max(0, o.optInt("max_text_length", 0));
        if (o.has("x") && o.has("y")) {
            opts.hasPoint = true;
            opts.x = o.getInt("x");
            opts.y = o.getInt("y");
        } else if (requirePoint) {
            return errJson("INVALID_ARGS", "set_text_at requires integer `x` and `y`.");
        }
        final TextOpts fo = opts;
        return runAxBounded(AX_DEFAULT_TIMEOUT_MS, () -> setTextCore(fo, text), "set_text");
    }

    private NodeFilter editableFilter() {
        return n -> n.isEditable();
    }

    private AccessibilityNodeInfo findDeepestAt(AccessibilityNodeInfo node, int x, int y, int depth, NodeFilter f,
                                                HashSet<AccessibilityNodeInfo> path) {
        if (node == null || depth > 80) {
            return null;
        }
        if (!path.add(node)) {
            return null;
        }
        try {
            Rect r = new Rect();
            node.getBoundsInScreen(r);
            boolean inside = r.contains(x, y);
            if (depth > 0 && !r.isEmpty() && !inside) {
                return null;
            }
            AccessibilityNodeInfo best = null;
            int n = node.getChildCount();
            for (int i = n - 1; i >= 0 && best == null; i--) { // later siblings draw on top
                AccessibilityNodeInfo c = null;
                try {
                    c = node.getChild(i);
                } catch (RuntimeException e) {
                    continue;
                }
                if (c == null) {
                    continue;
                }
                AccessibilityNodeInfo found = findDeepestAt(c, x, y, depth + 1, f, path);
                if (found != null) {
                    best = found;
                }
                if (found != c) {
                    recycleNode(c);
                }
            }
            if (best != null) {
                return best;
            }
            if (inside && f.accept(node)) {
                return node;
            }
            return null;
        } finally {
            path.remove(node);
        }
    }

    private AccessibilityNodeInfo findAtPoint(UiAutomation ua, int displayId, int x, int y, NodeFilter f) {
        RootSet rs = collectRoots(ua, displayId);
        AccessibilityNodeInfo result = null;
        HashSet<AccessibilityNodeInfo> path = new HashSet<>();
        try {
            for (RootEntry e : rs.entries) {
                path.clear();
                AccessibilityNodeInfo hit = findDeepestAt(e.root, x, y, 0, f, path);
                if (hit != null) {
                    result = hit;
                    break;
                }
            }
        } finally {
            for (RootEntry e : rs.entries) {
                if (e.root != result) {
                    recycleNode(e.root);
                }
            }
        }
        return result;
    }

    private AccessibilityNodeInfo findFocusedEditableOn(UiAutomation ua, int displayId) {
        if (displayId < 0) {
            AccessibilityNodeInfo target = ua.findFocus(AccessibilityNodeInfo.FOCUS_INPUT);
            if (target != null) {
                return target;
            }
        }
        RootSet rs = collectRoots(ua, displayId);
        AccessibilityNodeInfo result = null;
        HashSet<AccessibilityNodeInfo> path = new HashSet<>();
        try {
            for (RootEntry e : rs.entries) {
                AccessibilityNodeInfo f = null;
                try {
                    f = e.root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT);
                } catch (RuntimeException ignored) {
                }
                if (f == null) {
                    path.clear();
                    f = findFocusedEditable(e.root, 0, path);
                }
                if (f != null) {
                    result = f;
                    break;
                }
            }
        } finally {
            for (RootEntry e : rs.entries) {
                if (e.root != result) {
                    recycleNode(e.root);
                }
            }
        }
        return result;
    }

    private static String clampText(String text, int maxLen) {
        if (maxLen <= 0 || text.length() <= maxLen) {
            return text;
        }
        int cut = maxLen;
        if (cut > 0 && Character.isHighSurrogate(text.charAt(cut - 1))) {
            cut--;
        }
        return text.substring(0, Math.max(0, cut));
    }

    private String setTextCore(TextOpts opts, String text) throws Exception {
        UiAutomation ua = ensureUiAutomation();
        clearAxCache(ua);
        AccessibilityNodeInfo target;
        if (opts.hasPoint) {
            target = findAtPoint(ua, opts.displayId, opts.x, opts.y, editableFilter());
            if (target == null) {
                return errJson("NO_EDITABLE_AT_POINT", "No editable node at (" + opts.x + "," + opts.y + ").");
            }
        } else {
            target = findFocusedEditableOn(ua, opts.displayId);
            if (target == null) {
                return errJson("NO_FOCUSED_INPUT", "No focused editable input field found.");
            }
        }
        try {
            boolean password = target.isPassword();
            int limit = opts.maxLen;
            int nodeMax = target.getMaxTextLength();
            if (nodeMax > 0 && (limit <= 0 || nodeMax < limit)) {
                limit = nodeMax;
            }
            String finalText;
            int caret;
            boolean truncated;
            if (!opts.clear && !password) {
                boolean hintShown = Build.VERSION.SDK_INT >= 26 && target.isShowingHintText();
                String cur = hintShown ? "" : charSeqStr(target.getText());
                int s = target.getTextSelectionStart();
                int e = target.getTextSelectionEnd();
                if (s < 0 || e < 0) {
                    s = cur.length();
                    e = cur.length();
                }
                s = Math.min(s, cur.length());
                e = Math.min(e, cur.length());
                if (s > e) {
                    int tmp = s;
                    s = e;
                    e = tmp;
                }
                String insert = text;
                if (limit > 0) {
                    int room = limit - (cur.length() - (e - s));
                    insert = room <= 0 ? "" : clampText(text, room);
                }
                truncated = insert.length() != text.length();
                finalText = cur.substring(0, s) + insert + cur.substring(e);
                caret = s + insert.length();
            } else {
                finalText = clampText(text, limit);
                truncated = finalText.length() != text.length();
                caret = finalText.length();
            }
            Bundle args = new Bundle();
            args.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, finalText);
            boolean ok = target.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args);
            if (ok) {
                try {
                    Bundle sel = new Bundle();
                    sel.putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_START_INT, caret);
                    sel.putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_END_INT, caret);
                    target.performAction(AccessibilityNodeInfo.ACTION_SET_SELECTION, sel);
                } catch (Throwable ignored) {
                }
            }
            target.refresh();
            String readback = password ? "" : charSeqStr(target.getText());
            String pkg = charSeqStr(target.getPackageName());
            String resId = target.getViewIdResourceName() != null ? target.getViewIdResourceName() : "";
            boolean verified = ok && !password && readback.equals(finalText);
            boolean supSet = false;
            boolean supPaste = false;
            try {
                List<AccessibilityNodeInfo.AccessibilityAction> acts = target.getActionList();
                if (acts != null) {
                    supSet = hasActionId(acts, AccessibilityNodeInfo.AccessibilityAction.ACTION_SET_TEXT.getId());
                    supPaste = hasActionId(acts, AccessibilityNodeInfo.AccessibilityAction.ACTION_PASTE.getId());
                }
            } catch (Throwable ignored) {
            }
            return "{\"ok\":" + ok
                    + ",\"supports_set_text\":" + supSet
                    + ",\"supports_paste\":" + supPaste
                    + ",\"applied\":" + ok
                    + ",\"password\":" + password
                    + ",\"package\":" + jsonStr(pkg)
                    + ",\"resource_id\":" + jsonStr(resId)
                    + ",\"readback_text\":" + jsonStr(readback)
                    + ",\"text\":" + jsonStr(readback)
                    + ",\"verified\":" + verified
                    + ",\"truncated\":" + truncated
                    + ",\"caret\":" + caret + "}";
        } finally {
            recycleNode(target);
        }
    }

    // ------------------------------------------------------------------
    // Rev 7: IME-safe paste with clipboard snapshot -> paste -> restore (in `finally`)
    // ------------------------------------------------------------------

    private static final String CLIP_LABEL = "agent-android";
    private static final long IME_PASTE_DEFAULT_SETTLE_MS = 120L;

    /**
     * JSON payload: {"text":..,"x":..,"y":..,"display_id":..,"settle_ms":..,"allow_keycode":bool}.
     * The pasted text is never echoed back or logged; only lengths / booleans are returned.
     */
    private String imePasteJson(String payload) throws Exception {
        JSONObject o = new JSONObject(payload == null || payload.trim().isEmpty() ? "{}" : payload);
        final String text = o.optString("text", "");
        final TextOpts opts = new TextOpts();
        opts.displayId = o.optInt("display_id", -1);
        if (o.has("x") && o.has("y")) {
            opts.hasPoint = true;
            opts.x = o.getInt("x");
            opts.y = o.getInt("y");
        }
        final long settleMs = Math.max(0L, Math.min(2000L, o.optLong("settle_ms", IME_PASTE_DEFAULT_SETTLE_MS)));
        final boolean allowKeycode = o.optBoolean("allow_keycode", true);
        return runAxBounded(AX_DEFAULT_TIMEOUT_MS, () -> imePasteCore(opts, text, settleMs, allowKeycode), "ime_paste");
    }

    private String imePasteCore(TextOpts opts, String text, long settleMs, boolean allowKeycode) throws Exception {
        if (text == null || text.isEmpty()) {
            return errJson("INVALID_ARGS", "ime_paste requires non-empty `text`.");
        }
        UiAutomation ua = ensureUiAutomation();
        clearAxCache(ua);
        AccessibilityNodeInfo target = opts.hasPoint
                ? findAtPoint(ua, opts.displayId, opts.x, opts.y, editableFilter())
                : findFocusedEditableOn(ua, opts.displayId);
        if (target == null) {
            return opts.hasPoint
                    ? errJson("NO_EDITABLE_AT_POINT", "No editable node at (" + opts.x + "," + opts.y + ").")
                    : errJson("NO_FOCUSED_INPUT", "No focused editable input field found.");
        }
        Object svc;
        ClipData prev;
        try {
            svc = ensureClipboardService();
            prev = invokeGetPrimaryClip(svc);
        } catch (Throwable t) {
            recycleNode(target);
            return errJson("CLIPBOARD_SNAPSHOT_FAILED",
                    "Could not snapshot the current clipboard; refusing to overwrite it.");
        }
        boolean hadPrevious = prev != null && prev.getItemCount() > 0;
        boolean mutated = false;
        boolean restored = false;
        boolean pasted = false;
        boolean password = false;
        boolean verified = false;
        boolean supportsPaste = false;
        String method = "none";
        long startEpoch = releaseEpoch.get();
        try {
            password = target.isPassword();
            boolean hintShown = Build.VERSION.SDK_INT >= 26 && target.isShowingHintText();
            String before = (password || hintShown) ? "" : charSeqStr(target.getText());
            // On secondary / virtual displays (displayId > 0), skip ACTION_FOCUS so background IME paste
            // never steals display 0's active window or IME focus.
            if (opts.hasPoint && !target.isFocused() && opts.displayId <= 0) {
                try {
                    target.performAction(AccessibilityNodeInfo.ACTION_FOCUS);
                } catch (Throwable ignored) {
                }
            }
            ClipData clip = ClipData.newPlainText(CLIP_LABEL, text);
            invokeSetPrimaryClip(svc, clip);
            mutated = true;
            syncSamsungClipboard(text, clip);
            // Set clipboard BEFORE attempting ACTION_PASTE: Android EditText hides ACTION_PASTE
            // from getActionList() while the clipboard is empty (including right after a prior
            // ime_paste cleared it).
            if (releaseEpoch.get() == startEpoch) {
                pasted = target.performAction(AccessibilityNodeInfo.ACTION_PASTE);
                if (pasted) {
                    method = "action_paste";
                    supportsPaste = true;
                }
            }
            if (!supportsPaste) {
                try {
                    target.refresh();
                    List<AccessibilityNodeInfo.AccessibilityAction> acts = target.getActionList();
                    supportsPaste = acts != null
                            && hasActionId(acts, AccessibilityNodeInfo.AccessibilityAction.ACTION_PASTE.getId());
                } catch (Throwable ignored) {
                }
            }
            if (!pasted && allowKeycode && releaseEpoch.get() == startEpoch) {
                ensureInputManager();
                int disp = opts.displayId < 0 ? 0 : opts.displayId;
                if (interactiveGuard(disp) == null) {
                    long t = SystemClock.uptimeMillis();
                    boolean down = injectRaw(keyEvent(t, KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_PASTE, 0, 0, 0, disp),
                            INJECT_WAIT_FOR_FINISH);
                    boolean up = injectRaw(keyEvent(t, KeyEvent.ACTION_UP, KeyEvent.KEYCODE_PASTE, 0, 0, 0, disp),
                            INJECT_WAIT_FOR_FINISH);
                    pasted = down && up;
                    if (pasted) {
                        method = "keycode_paste";
                    }
                }
            }
            if (pasted && settleMs > 0L) {
                // Let the target app read the clipboard before the prior clip is restored.
                sleepMsWithEpoch(settleMs, startEpoch);
            }
            if (pasted && !password) {
                try {
                    target.refresh();
                    String after = charSeqStr(target.getText());
                    verified = after.contains(text) && !after.equals(before);
                } catch (Throwable ignored) {
                }
            }
        } finally {
            if (mutated) {
                restored = restoreClipboard(svc, prev);
            }
            recycleNode(target);
        }
        return "{\"ok\":" + pasted
                + ",\"pasted\":" + pasted
                + ",\"method\":" + jsonStr(method)
                + ",\"supports_paste\":" + supportsPaste
                + ",\"password\":" + password
                + ",\"verified\":" + verified
                + ",\"length\":" + text.length()
                + ",\"had_previous_clip\":" + hadPrevious
                + ",\"clipboard_restored\":" + restored
                + (pasted ? "" : ",\"error\":\"PASTE_FAILED\",\"message\":"
                        + jsonStr("Target rejected ACTION_PASTE and KEYCODE_PASTE (or release_all interrupted)."))
                + "}";
    }

    /** Restore a snapshotted clip (full ClipData, falling back to its first text item), or clear it. */
    private boolean restoreClipboard(Object svc, ClipData prev) {
        if (prev != null && prev.getItemCount() > 0) {
            CharSequence firstText = null;
            try {
                firstText = prev.getItemAt(0).getText();
            } catch (Throwable ignored) {
            }
            try {
                invokeSetPrimaryClip(svc, prev);
                if (firstText != null) {
                    syncSamsungClipboard(firstText.toString(), prev);
                }
                return true;
            } catch (Throwable ignored) {
            }
            if (firstText != null) {
                try {
                    ClipData textOnly = ClipData.newPlainText(prev.getDescription() != null
                            ? charSeqStr(prev.getDescription().getLabel()) : "", firstText);
                    invokeSetPrimaryClip(svc, textOnly);
                    syncSamsungClipboard(firstText.toString(), textOnly);
                    return true;
                } catch (Throwable ignored) {
                }
            }
            return false;
        }
        return clearClipboard(svc);
    }

    private boolean clearClipboard(Object svc) {
        for (Method m : svc.getClass().getMethods()) {
            if (!"clearPrimaryClip".equals(m.getName()) || m.isSynthetic() || m.isBridge()) {
                continue;
            }
            Object[] args = bindClipboardArgs(m.getParameterTypes(), null);
            if (args == null) {
                continue;
            }
            try {
                m.invoke(svc, args);
                return true;
            } catch (Throwable ignored) {
            }
        }
        try {
            invokeSetPrimaryClip(svc, ClipData.newPlainText("", ""));
            return true;
        } catch (Throwable ignored) {
            return false;
        }
    }

    // ------------------------------------------------------------------
    // Rev 7: `fast_mode` pipelined binary command channel (authenticated control socket)
    //
    // Request frame : u32 BE body_len | u8 op | u8 flags | u32 seq | op payload (BE)
    // Ack frame     : u32 BE body_len | u8 status | u32 seq | u32 elapsed_us | u16 detail_len | detail (JSON)
    // Frames are processed strictly in order, so clients may pipeline many frames per write.
    // ------------------------------------------------------------------

    private static final int FAST_MAX_FRAME = 1024 * 1024;
    private static final int FAST_HEADER_BYTES = 6;
    private static final int FAST_FLAG_NO_ACK = 0x01;
    private static final int FAST_OP_TAP = 0x01;
    private static final int FAST_OP_SWIPE = 0x02;
    private static final int FAST_OP_KEY = 0x03;
    private static final int FAST_OP_SET_TEXT = 0x04;
    private static final int FAST_OP_IME_PASTE = 0x05;
    private static final int FAST_OP_PING = 0x06;
    private static final int FAST_OP_RELEASE_ALL = 0x07;
    private static final int FAST_STATUS_OK = 0;
    private static final int FAST_STATUS_FAILED = 1;
    private static final int FAST_STATUS_BAD_REQUEST = 2;
    private static final int FAST_STATUS_UNKNOWN_OP = 3;
    private static final int FAST_TEXT_CLEAR = 0x01;
    private static final int FAST_TEXT_HAS_POINT = 0x02;
    private static final int FAST_MAX_DETAIL = 8192;

    /** Fill `dst[0..len)`; returns false on clean EOF before the first byte. */
    private static boolean readFullyFast(LineReader reader, byte[] dst, int len, boolean idleAllowed)
            throws IOException {
        int off = 0;
        while (off < len) {
            int n;
            try {
                n = reader.readRaw(dst, off, len - off);
            } catch (IOException e) {
                if (LineReader.isTimeout(e)) {
                    throw new ReadTimeoutException(off > 0 || !idleAllowed);
                }
                throw e;
            }
            if (n < 0) {
                if (off == 0) {
                    return false;
                }
                throw new EOFException("fast_mode frame truncated");
            }
            off += n;
        }
        return true;
    }

    private static void writeFastAck(OutputStream out, int status, int seq, long elapsedUs, String detail)
            throws IOException {
        byte[] d = detail == null ? new byte[0] : detail.getBytes(StandardCharsets.UTF_8);
        if (d.length > FAST_MAX_DETAIL) {
            d = ("{\"ok\":" + (status == FAST_STATUS_OK) + ",\"detail_truncated\":true}")
                    .getBytes(StandardCharsets.UTF_8);
        }
        ByteBuffer bb = ByteBuffer.allocate(4 + 11 + d.length).order(ByteOrder.BIG_ENDIAN);
        bb.putInt(11 + d.length);
        bb.put((byte) status);
        bb.putInt(seq);
        bb.putInt((int) Math.max(0L, Math.min(0xFFFFFFFFL, elapsedUs)));
        bb.putShort((short) d.length);
        bb.put(d);
        out.write(bb.array());
        out.flush();
    }

    /** Strip any echoed text from a command result before it crosses the fast channel. */
    private static String sanitizeFastDetail(String json) {
        try {
            JSONObject o = new JSONObject(json);
            o.remove("text");
            o.remove("readback_text");
            return o.toString();
        } catch (Throwable t) {
            return "{\"ok\":false,\"error\":\"BAD_DETAIL\"}";
        }
    }

    private static boolean resultOk(String json) {
        try {
            return new JSONObject(json).optBoolean("ok", false);
        } catch (Throwable t) {
            return false;
        }
    }

    private static String readFastText(ByteBuffer bb) {
        int len = bb.getInt();
        if (len < 0 || len > bb.remaining()) {
            throw new java.nio.BufferUnderflowException();
        }
        byte[] raw = new byte[len];
        bb.get(raw);
        return new String(raw, StandardCharsets.UTF_8);
    }

    private String executeFastOp(int op, ByteBuffer bb) throws Exception {
        switch (op) {
            case FAST_OP_TAP: {
                int x = bb.getInt();
                int y = bb.getInt();
                int hold = bb.getInt();
                int disp = bb.getInt();
                return injectTapJson(x + " " + y + " " + hold + " " + disp);
            }
            case FAST_OP_SWIPE: {
                int x1 = bb.getInt();
                int y1 = bb.getInt();
                int x2 = bb.getInt();
                int y2 = bb.getInt();
                int dur = bb.getInt();
                int steps = bb.getInt();
                int disp = bb.getInt();
                return injectDragJson(x1 + " " + y1 + " " + x2 + " " + y2 + " " + steps + " " + dur + " 0 " + disp);
            }
            case FAST_OP_KEY: {
                int keycode = bb.getInt();
                int meta = bb.getInt();
                int hold = bb.getInt();
                int disp = bb.getInt();
                return injectKeyJson(keycode + " " + meta + " " + hold + " " + disp);
            }
            case FAST_OP_SET_TEXT:
            case FAST_OP_IME_PASTE: {
                int tflags = bb.get() & 0xFF;
                final TextOpts opts = new TextOpts();
                opts.displayId = bb.getInt();
                int x = bb.getInt();
                int y = bb.getInt();
                final String text = readFastText(bb);
                opts.clear = (tflags & FAST_TEXT_CLEAR) != 0;
                if ((tflags & FAST_TEXT_HAS_POINT) != 0) {
                    opts.hasPoint = true;
                    opts.x = x;
                    opts.y = y;
                }
                if (op == FAST_OP_SET_TEXT) {
                    return runAxBounded(AX_DEFAULT_TIMEOUT_MS, () -> setTextCore(opts, text), "set_text");
                }
                return runAxBounded(AX_DEFAULT_TIMEOUT_MS,
                        () -> imePasteCore(opts, text, IME_PASTE_DEFAULT_SETTLE_MS, true), "ime_paste");
            }
            default:
                return null;
        }
    }

    private void serveFastMode(LineReader reader, OutputStream out) throws IOException {
        byte[] hdr = new byte[4];
        long lastActivity = SystemClock.uptimeMillis();
        while (!quitRequested.get()) {
            try {
                if (!readFullyFast(reader, hdr, 4, true)) {
                    return;
                }
            } catch (ReadTimeoutException rt) {
                if (rt.midLine || SystemClock.uptimeMillis() - lastActivity > IDLE_MAX_MS) {
                    return;
                }
                continue;
            }
            int len = ByteBuffer.wrap(hdr).order(ByteOrder.BIG_ENDIAN).getInt();
            if (len < FAST_HEADER_BYTES || len > FAST_MAX_FRAME) {
                writeFastAck(out, FAST_STATUS_BAD_REQUEST, 0, 0L,
                        errJson("FAST_BAD_FRAME", "fast_mode frame length " + len + " out of range."));
                return;
            }
            byte[] body = new byte[len];
            try {
                if (!readFullyFast(reader, body, len, false)) {
                    return;
                }
            } catch (ReadTimeoutException rt) {
                return;
            }
            lastActivity = SystemClock.uptimeMillis();
            long t0 = System.nanoTime();
            ByteBuffer bb = ByteBuffer.wrap(body).order(ByteOrder.BIG_ENDIAN);
            int op = bb.get() & 0xFF;
            int flags = bb.get() & 0xFF;
            int seq = bb.getInt();
            int status;
            String detail;
            try {
                if (op == FAST_OP_PING) {
                    status = FAST_STATUS_OK;
                    detail = "{\"ok\":true,\"helper_rev\":" + HELPER_REV + ",\"fast_version\":" + FAST_VERSION + "}";
                } else if (op == FAST_OP_RELEASE_ALL) {
                    // Like line-mode release_all: never waits for commandLock.
                    detail = releaseAllJson();
                    status = FAST_STATUS_OK;
                } else {
                    String res;
                    synchronized (commandLock) {
                        res = executeFastOp(op, bb);
                    }
                    if (res == null) {
                        status = FAST_STATUS_UNKNOWN_OP;
                        detail = errJson("FAST_UNKNOWN_OP", "Unknown fast_mode op 0x" + Integer.toHexString(op));
                    } else {
                        status = resultOk(res) ? FAST_STATUS_OK : FAST_STATUS_FAILED;
                        detail = sanitizeFastDetail(res);
                    }
                }
            } catch (java.nio.BufferUnderflowException | NumberFormatException e) {
                status = FAST_STATUS_BAD_REQUEST;
                detail = errJson("FAST_BAD_FRAME", "Truncated or malformed payload for op 0x" + Integer.toHexString(op));
            } catch (Throwable t) {
                Throwable root = unwrap(t);
                status = FAST_STATUS_FAILED;
                if (root instanceof SecurityException && String.valueOf(root.getMessage()).contains("INJECT_EVENTS")) {
                    detail = errJson("INJECT_EVENTS_DENIED", XIAOMI_HINT);
                } else if (root instanceof UiAutomationConflictException) {
                    detail = errJson("UIAUTOMATION_CONFLICT", root.getMessage());
                } else {
                    detail = errJson("COMMAND_FAILED", root.getClass().getSimpleName());
                }
            }
            long elapsedUs = (System.nanoTime() - t0) / 1000L;
            if ((flags & FAST_FLAG_NO_ACK) == 0) {
                writeFastAck(out, status, seq, elapsedUs, detail);
            }
        }
    }

    /** payload: "<displayId|-1>" — zero-APK IME action on the focused editable (API 30+). */
    private String imeEnterJson(String payload) throws Exception {
        if (Build.VERSION.SDK_INT < 30) {
            return errJson("IME_ENTER_UNSUPPORTED", "ACTION_IME_ENTER requires Android 11 (API 30).");
        }
        int displayId = -1;
        String t = payload == null ? "" : payload.trim();
        if (!t.isEmpty()) {
            try {
                displayId = Integer.parseInt(t.split("\\s+")[0]);
            } catch (NumberFormatException ignored) {
            }
        }
        final int fDisplay = displayId;
        return runAxBounded(AX_DEFAULT_TIMEOUT_MS, () -> {
            UiAutomation ua = ensureUiAutomation();
            clearAxCache(ua);
            AccessibilityNodeInfo target = findFocusedEditableOn(ua, fDisplay);
            if (target == null) {
                return errJson("IME_ENTER_UNSUPPORTED", "No focused editable input field found.");
            }
            try {
                int id = AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.getId();
                boolean ok = target.performAction(id);
                if (!ok) {
                    return errJson("IME_ENTER_UNSUPPORTED", "Focused field rejected ACTION_IME_ENTER.");
                }
                return "{\"ok\":true}";
            } finally {
                recycleNode(target);
            }
        }, "ime_enter");
    }

    /** payload: "<x> <y> <value> [displayId]" (x<0 && y<0 => focused node) — precise SeekBar/Slider values. */
    private String setProgressJson(String payload) throws Exception {
        String[] parts = payload.trim().split("\\s+");
        if (parts.length < 3 || parts[0].isEmpty()) {
            return errJson("INVALID_ARGS", "set_progress requires `<x> <y> <value> [displayId]`");
        }
        final int x = Integer.parseInt(parts[0]);
        final int y = Integer.parseInt(parts[1]);
        final float value = Float.parseFloat(parts[2]);
        final int displayId = parts.length >= 4 ? Integer.parseInt(parts[3]) : -1;
        if (!Float.isFinite(value)) {
            return errJson("INVALID_ARGS", "set_progress value must be finite.");
        }
        return runAxBounded(AX_DEFAULT_TIMEOUT_MS, () -> {
            UiAutomation ua = ensureUiAutomation();
            clearAxCache(ua);
            final int progressId = AccessibilityNodeInfo.AccessibilityAction.ACTION_SET_PROGRESS.getId();
            AccessibilityNodeInfo target;
            if (x < 0 && y < 0) {
                target = ua.findFocus(AccessibilityNodeInfo.FOCUS_INPUT);
                if (target == null) {
                    target = ua.findFocus(AccessibilityNodeInfo.FOCUS_ACCESSIBILITY);
                }
            } else {
                target = findAtPoint(ua, displayId, x, y, n -> {
                    try {
                        return n.getRangeInfo() != null || hasActionId(n.getActionList(), progressId);
                    } catch (RuntimeException e) {
                        return false;
                    }
                });
            }
            if (target == null) {
                return errJson("NO_PROGRESS_NODE", "No range/progress node found at the requested location.");
            }
            try {
                Bundle args = new Bundle();
                args.putFloat(AccessibilityNodeInfo.ACTION_ARGUMENT_PROGRESS_VALUE, value);
                boolean ok = target.performAction(progressId, args);
                target.refresh();
                float cur = value;
                try {
                    AccessibilityNodeInfo.RangeInfo ri = target.getRangeInfo();
                    if (ri != null && Float.isFinite(ri.getCurrent())) {
                        cur = ri.getCurrent();
                    }
                } catch (Throwable ignored) {
                }
                return "{\"ok\":" + ok + ",\"value\":" + Float.toString(cur) + ",\"requested\":" + Float.toString(value) + "}";
            } finally {
                recycleNode(target);
            }
        }, "set_progress");
    }

    private AccessibilityNodeInfo findFocusedEditable(AccessibilityNodeInfo node, int depth,
                                                      HashSet<AccessibilityNodeInfo> path) {
        if (node == null || depth > 80) {
            return null;
        }
        if (!path.add(node)) {
            return null;
        }
        try {
            if (node.isFocused() && node.isEditable()) {
                return node;
            }
            int count = node.getChildCount();
            for (int i = 0; i < count; i++) {
                AccessibilityNodeInfo child = null;
                try {
                    child = node.getChild(i);
                } catch (RuntimeException e) {
                    continue;
                }
                if (child == null) {
                    continue;
                }
                AccessibilityNodeInfo found = findFocusedEditable(child, depth + 1, path);
                if (found != null) {
                    if (found != child) {
                        recycleNode(child);
                    }
                    return found;
                }
                recycleNode(child);
            }
            return null;
        } finally {
            path.remove(node);
        }
    }

    // ------------------------------------------------------------------
    // Rev 4: 10-Finger PointersState + TouchPlan (refresh-rate-adaptive)
    // ------------------------------------------------------------------

    private static final int MAX_POINTERS = 10;

    private static final class ActivePointer {
        final int pointerId;
        final int localId;
        float x;
        float y;
        float pressure;

        ActivePointer(int pointerId, int localId, float x, float y, float pressure) {
            this.pointerId = pointerId;
            this.localId = localId;
            this.x = x;
            this.y = y;
            this.pressure = pressure;
        }
    }

    /** Tracks up to MAX_POINTERS concurrent fingers for a single display and builds valid MotionEvents. */
    private final class PointersState {
        final int displayId;
        long downTime;
        final boolean[] usedLocalIds = new boolean[MAX_POINTERS];
        final List<ActivePointer> active = new ArrayList<>(MAX_POINTERS);

        PointersState(int displayId) {
            this.displayId = displayId;
        }

        private int indexOf(int pointerId) {
            for (int i = 0; i < active.size(); i++) {
                if (active.get(i).pointerId == pointerId) {
                    return i;
                }
            }
            return -1;
        }

        private int allocLocalId() {
            for (int i = 0; i < MAX_POINTERS; i++) {
                if (!usedLocalIds[i]) {
                    usedLocalIds[i] = true;
                    return i;
                }
            }
            return -1;
        }

        private MotionEvent.PointerProperties[] buildProps() {
            int n = active.size();
            MotionEvent.PointerProperties[] props = new MotionEvent.PointerProperties[n];
            for (int i = 0; i < n; i++) {
                props[i] = finger(active.get(i).localId);
            }
            return props;
        }

        private MotionEvent.PointerCoords[] buildCoords() {
            int n = active.size();
            MotionEvent.PointerCoords[] coords = new MotionEvent.PointerCoords[n];
            for (int i = 0; i < n; i++) {
                ActivePointer ap = active.get(i);
                coords[i] = touchCoords(ap.x, ap.y, ap.pressure);
            }
            return coords;
        }

        synchronized boolean down(int pointerId, float x, float y, float pressure) throws Exception {
            if (indexOf(pointerId) >= 0) {
                return move(pointerId, x, y, pressure);
            }
            int localId = allocLocalId();
            if (localId < 0) {
                return false;
            }
            active.add(new ActivePointer(pointerId, localId, x, y, pressure > 0f ? pressure : 1.0f));
            int count = active.size();
            int action;
            if (count == 1) {
                downTime = SystemClock.uptimeMillis();
                action = MotionEvent.ACTION_DOWN;
            } else {
                int idx = count - 1;
                action = MotionEvent.ACTION_POINTER_DOWN | (idx << MotionEvent.ACTION_POINTER_INDEX_SHIFT);
            }
            boolean ok = false;
            try {
                ok = injectMotion(
                        motion(downTime, action, count, buildProps(), buildCoords(), displayId),
                        INJECT_WAIT_FOR_FINISH);
            } finally {
                if (!ok) {
                    int rollbackIdx = indexOf(pointerId);
                    if (rollbackIdx >= 0) {
                        ActivePointer removed = active.remove(rollbackIdx);
                        usedLocalIds[removed.localId] = false;
                    }
                }
            }
            return ok;
        }

        synchronized boolean move(int pointerId, float x, float y, float pressure) throws Exception {
            int idx = indexOf(pointerId);
            if (idx < 0) {
                return false;
            }
            ActivePointer ap = active.get(idx);
            ap.x = x;
            ap.y = y;
            ap.pressure = pressure > 0f ? pressure : 1.0f;
            return injectMotion(
                    motion(downTime, MotionEvent.ACTION_MOVE, active.size(), buildProps(), buildCoords(), displayId),
                    INJECT_ASYNC);
        }

        synchronized boolean up(int pointerId, float x, float y, float pressure) throws Exception {
            int idx = indexOf(pointerId);
            if (idx < 0) {
                return false;
            }
            ActivePointer ap = active.get(idx);
            ap.x = x;
            ap.y = y;
            ap.pressure = 0.0f;
            int count = active.size();
            int action = (count == 1)
                    ? MotionEvent.ACTION_UP
                    : (MotionEvent.ACTION_POINTER_UP | (idx << MotionEvent.ACTION_POINTER_INDEX_SHIFT));
            boolean ok = false;
            try {
                ok = injectMotion(
                        motion(downTime, action, count, buildProps(), buildCoords(), displayId),
                        INJECT_WAIT_FOR_FINISH);
            } finally {
                active.remove(idx);
                usedLocalIds[ap.localId] = false;
            }
            return ok;
        }

        synchronized boolean cancel(int pointerId, float x, float y) throws Exception {
            int idx = indexOf(pointerId);
            if (idx < 0) {
                return true;
            }
            if (active.size() == 1) {
                active.get(0).x = x;
                active.get(0).y = y;
                active.get(0).pressure = 0.0f;
                cancelAll();
                return true;
            }
            ActivePointer ap = active.get(idx);
            ap.x = x;
            ap.y = y;
            ap.pressure = 0.0f;
            int action = MotionEvent.ACTION_POINTER_UP | (idx << MotionEvent.ACTION_POINTER_INDEX_SHIFT);
            long now = Math.max(downTime, SystemClock.uptimeMillis());
            int flags = (Build.VERSION.SDK_INT >= 33 ? 0x20 : 0) // FLAG_CANCELED on API 33+
                    | (displayId > 0 ? MOTION_EVENT_FLAG_NO_FOCUS_CHANGE : 0);
            MotionEvent ev = MotionEvent.obtain(downTime, now, action, active.size(), buildProps(), buildCoords(),
                    0, 0, 1.0f, 1.0f, 0, 0, InputDevice.SOURCE_TOUCHSCREEN, flags);
            applyDisplayId(ev, displayId);
            try {
                return injectMotion(ev, INJECT_WAIT_FOR_FINISH);
            } finally {
                active.remove(idx);
                usedLocalIds[ap.localId] = false;
            }
        }

        synchronized int cancelAll() {
            int count = active.size();
            if (count == 0) {
                return 0;
            }
            try {
                cancelGesture(downTime, count, buildProps(), buildCoords(), displayId);
            } finally {
                active.clear();
                Arrays.fill(usedLocalIds, false);
            }
            return count;
        }
    }

    private float queryDisplayRefreshRate(int displayId) {
        Object info = queryDisplayInfo(displayId);
        if (info != null) {
            float rate = floatField(info, "renderFrameRate", 0f);
            if (!(rate > 0f) || !Float.isFinite(rate)) {
                rate = floatField(info, "refreshRate", 0f);
            }
            if (rate >= 24f && rate <= 240f && Float.isFinite(rate)) {
                return rate;
            }
        }
        return 60.0f;
    }

    private static final class TouchPlanStep {
        final long tMs;
        final int pointerId;
        final String action;
        final float x;
        final float y;
        final float pressure;
        final int displayId;
        final int order;

        TouchPlanStep(long tMs, int pointerId, String action, float x, float y, float pressure, int displayId, int order) {
            this.tMs = tMs;
            this.pointerId = pointerId;
            this.action = action;
            this.x = x;
            this.y = y;
            this.pressure = pressure;
            this.displayId = displayId;
            this.order = order;
        }
    }

    private String injectTouchPlanJson(String payload) throws Exception {
        if (payload == null || payload.trim().isEmpty()) {
            return errJson("INVALID_ARGS", "inject_touch_plan requires a JSON payload");
        }
        String trimmed = payload.trim();
        int defaultDisplayId = 0;
        JSONArray arr;
        if (trimmed.startsWith("[")) {
            arr = new JSONArray(trimmed);
        } else {
            JSONObject obj = new JSONObject(trimmed);
            if (obj.has("display_id") && !obj.isNull("display_id")) {
                defaultDisplayId = obj.getInt("display_id");
            } else if (obj.has("display") && !obj.isNull("display")) {
                defaultDisplayId = obj.getInt("display");
            }
            arr = obj.optJSONArray("steps");
        }
        if (arr == null || arr.length() == 0) {
            return errJson("INVALID_ARGS", "inject_touch_plan requires a non-empty `steps` array");
        }
        if (arr.length() > 4096) {
            return errJson("INVALID_ARGS", "inject_touch_plan supports at most 4096 steps");
        }

        List<TouchPlanStep> steps = new ArrayList<>(arr.length());
        for (int i = 0; i < arr.length(); i++) {
            JSONObject s = arr.getJSONObject(i);
            long tMs = s.has("t_ms") ? s.getLong("t_ms") : s.optLong("t", 0L);
            if (tMs < 0L) {
                return errJson("INVALID_ARGS", "Step " + i + " has negative t_ms");
            }
            int ptr = s.has("pointer_id") ? s.getInt("pointer_id") : s.optInt("p", 0);
            String act = s.has("action") ? s.getString("action") : s.optString("a", "");
            act = act.toLowerCase(Locale.ROOT).trim();
            if (!"down".equals(act) && !"move".equals(act) && !"up".equals(act) && !"cancel".equals(act)) {
                return errJson("INVALID_ARGS", "Invalid touch action at step " + i + ": " + act);
            }
            float x = (float) s.getDouble("x");
            float y = (float) s.getDouble("y");
            if (!Float.isFinite(x) || !Float.isFinite(y)) {
                return errJson("INVALID_ARGS", "Non-finite coordinates at step " + i);
            }
            float defaultPressure = ("up".equals(act) || "cancel".equals(act)) ? 0.0f : 1.0f;
            float pressure = s.has("pressure") && !s.isNull("pressure")
                    ? (float) s.getDouble("pressure")
                    : defaultPressure;
            int disp = defaultDisplayId;
            if (s.has("display_id") && !s.isNull("display_id")) {
                disp = s.getInt("display_id");
            } else if (s.has("display") && !s.isNull("display")) {
                disp = s.getInt("display");
            }
            if (disp < 0) {
                return errJson("INVALID_ARGS", "Negative display_id at step " + i);
            }
            steps.add(new TouchPlanStep(tMs, ptr, act, x, y, pressure, disp, i));
        }

        Collections.sort(steps, (a, b) -> {
            int cmp = Long.compare(a.tMs, b.tMs);
            return cmp != 0 ? cmp : Integer.compare(a.order, b.order);
        });

        ensureInputManager();
        Set<Integer> checkedDisplays = new HashSet<>();
        for (TouchPlanStep st : steps) {
            if (checkedDisplays.add(st.displayId)) {
                String guard = interactiveGuard(st.displayId);
                if (guard != null) {
                    return guard;
                }
            }
        }
        Map<Integer, PointersState> states = new HashMap<>();
        Map<Integer, Long> minStepMsByDisplay = new HashMap<>();
        Map<Integer, Long> lastMoveMsByDisplay = new HashMap<>();
        for (Integer dispId : checkedDisplays) {
            PointersState ps = new PointersState(dispId);
            states.put(dispId, ps);
            synchronized (activePointerStates) {
                activePointerStates.add(ps);
            }
            float hz = queryDisplayRefreshRate(dispId);
            minStepMsByDisplay.put(dispId, Math.max(4L, Math.round(500.0 / hz)));
        }

        boolean ok = true;
        int executed = 0;
        long startEpoch = releaseEpoch.get();
        long startNs = System.nanoTime();
        long timeOffsetMs = 0L;
        try {
            for (TouchPlanStep st : steps) {
                if (releaseEpoch.get() != startEpoch) {
                    ok = false;
                    break;
                }
                long targetMs = st.tMs + timeOffsetMs;
                if ("move".equals(st.action)) {
                    Long prevMove = lastMoveMsByDisplay.get(st.displayId);
                    long minInterval = minStepMsByDisplay.get(st.displayId);
                    if (prevMove != null && targetMs - prevMove < minInterval) {
                        long delta = minInterval - (targetMs - prevMove);
                        targetMs += delta;
                        timeOffsetMs += delta;
                    }
                }
                if (!parkUntilWithEpoch(startNs + targetMs * 1_000_000L, startEpoch)) {
                    ok = false;
                    break;
                }
                PointersState ps = states.get(st.displayId);
                boolean stepOk;
                switch (st.action) {
                    case "down":
                        stepOk = ps.down(st.pointerId, st.x, st.y, st.pressure);
                        break;
                    case "move":
                        stepOk = ps.move(st.pointerId, st.x, st.y, st.pressure);
                        lastMoveMsByDisplay.put(st.displayId, targetMs);
                        break;
                    case "up":
                        stepOk = ps.up(st.pointerId, st.x, st.y, st.pressure);
                        break;
                    case "cancel":
                        stepOk = ps.cancel(st.pointerId, st.x, st.y);
                        break;
                    default:
                        stepOk = false;
                        break;
                }
                ok &= stepOk;
                executed++;
                if (!stepOk) {
                    break;
                }
            }
        } finally {
            for (PointersState ps : states.values()) {
                ps.cancelAll();
            }
            synchronized (activePointerStates) {
                activePointerStates.removeAll(states.values());
            }
        }
        return injectResult(ok, ",\"steps\":" + executed + ",\"display_id\":" + defaultDisplayId);
    }

    // ------------------------------------------------------------------
    // Rev 4: Binary Low-Latency InputFast Channel (<socket>_input)
    // ------------------------------------------------------------------

    private static final int INPUT_FAST_FRAME_BYTES = 30;
    private static final int INPUT_FAST_FLAG_NO_ACK = 0x01;
    private static final int INPUT_FAST_QUEUE_CAP = 256;

    private static final class FastInputCmd {
        final int kind;
        final int displayId;
        final int pointerId;
        final int action;
        final float x;
        final float y;
        final float pressure;
        final int meta;
        final boolean wantAck;
        final CountDownLatch latch;
        volatile boolean ok;

        FastInputCmd(int kind, int displayId, int pointerId, int action,
                     float x, float y, float pressure, int meta, boolean wantAck) {
            this.kind = kind;
            this.displayId = displayId;
            this.pointerId = pointerId;
            this.action = action;
            this.x = x;
            this.y = y;
            this.pressure = pressure;
            this.meta = meta;
            this.wantAck = wantAck;
            this.latch = wantAck ? new CountDownLatch(1) : null;
        }
    }

    private final class InputFastSession {
        final String socketName;
        final LocalServerSocket server;
        final AtomicBoolean running = new AtomicBoolean(true);
        final LinkedBlockingQueue<FastInputCmd> queue = new LinkedBlockingQueue<>(INPUT_FAST_QUEUE_CAP);
        final Object stateLock = new Object();
        final Map<Integer, PointersState> pointersByDisplay = new HashMap<>();
        final Map<Long, Long> keyDownTimes = new HashMap<>();
        volatile LocalSocket activeClient;
        Thread inputThread;
        Thread netThread;

        InputFastSession(String socketName) throws IOException {
            this.socketName = socketName;
            this.server = new LocalServerSocket(socketName);
        }

        void start() {
            inputThread = new Thread(this::runInputLoop, "agent-android-input-fast");
            inputThread.setDaemon(true);
            inputThread.start();

            netThread = new Thread(this::runNetLoop, "agent-android-input-fast-net");
            netThread.setDaemon(true);
            netThread.start();
        }

        private PointersState stateForLocked(int displayId) {
            PointersState ps = pointersByDisplay.get(displayId);
            if (ps == null) {
                ps = new PointersState(displayId);
                pointersByDisplay.put(displayId, ps);
                synchronized (activePointerStates) {
                    activePointerStates.add(ps);
                }
            }
            return ps;
        }

        private int[] releaseAllStateLocked() {
            int ptrCount = 0;
            for (PointersState ps : pointersByDisplay.values()) {
                try {
                    ptrCount += ps.cancelAll();
                } catch (Throwable ignored) {
                }
            }
            int keyCount = 0;
            long now = SystemClock.uptimeMillis();
            for (Map.Entry<Long, Long> entry : keyDownTimes.entrySet()) {
                long keyId = entry.getKey();
                int displayId = (int) (keyId >>> 32);
                int keyCode = (int) (keyId & 0xFFFFFFFFL);
                long downTs = entry.getValue() != null ? entry.getValue() : now;
                try {
                    injectRaw(
                            keyEvent(downTs, KeyEvent.ACTION_UP, keyCode, 0, 0, KeyEvent.FLAG_CANCELED, displayId),
                            INJECT_WAIT_FOR_FINISH);
                } catch (Throwable ignored) {
                }
                keyCount++;
            }
            keyDownTimes.clear();
            return new int[]{ptrCount, keyCount};
        }

        int[] releaseAllNow() {
            drainPendingWithError();
            synchronized (stateLock) {
                return releaseAllStateLocked();
            }
        }

        private void runInputLoop() {
            try {
                while (running.get()) {
                    FastInputCmd cmd;
                    try {
                        cmd = queue.take();
                    } catch (InterruptedException ie) {
                        if (!running.get()) {
                            break;
                        }
                        continue;
                    }
                    boolean ok = false;
                    try {
                        synchronized (stateLock) {
                            if (cmd.kind == 1) { // touch
                                PointersState ps = stateForLocked(cmd.displayId);
                                switch (cmd.action) {
                                    case 0:
                                        ok = ps.down(cmd.pointerId, cmd.x, cmd.y, cmd.pressure);
                                        break;
                                    case 1:
                                        ok = ps.move(cmd.pointerId, cmd.x, cmd.y, cmd.pressure);
                                        break;
                                    case 2:
                                        ok = ps.up(cmd.pointerId, cmd.x, cmd.y, cmd.pressure);
                                        break;
                                    case 3:
                                        ok = ps.cancel(cmd.pointerId, cmd.x, cmd.y);
                                        break;
                                    default:
                                        ok = false;
                                        break;
                                }
                            } else if (cmd.kind == 2) { // key (pointerId carries keycode)
                                long now = SystemClock.uptimeMillis();
                                long keyId = (((long) cmd.displayId) << 32) | (cmd.pointerId & 0xFFFFFFFFL);
                                long downTs;
                                int keyAction;
                                int repeat = 0;
                                int flags = 0;
                                if (cmd.action == 0) {
                                    keyAction = KeyEvent.ACTION_DOWN;
                                    downTs = now;
                                    keyDownTimes.put(keyId, downTs);
                                } else if (cmd.action == 1) {
                                    keyAction = KeyEvent.ACTION_DOWN;
                                    repeat = 1;
                                    Long prev = keyDownTimes.get(keyId);
                                    downTs = prev != null ? prev : now;
                                } else if (cmd.action == 3) {
                                    keyAction = KeyEvent.ACTION_UP;
                                    flags = KeyEvent.FLAG_CANCELED;
                                    Long prev = keyDownTimes.remove(keyId);
                                    downTs = prev != null ? prev : now;
                                } else {
                                    keyAction = KeyEvent.ACTION_UP;
                                    Long prev = keyDownTimes.remove(keyId);
                                    downTs = prev != null ? prev : now;
                                }
                                ok = injectRaw(
                                        keyEvent(downTs, keyAction, cmd.pointerId, repeat, cmd.meta, flags, cmd.displayId),
                                        cmd.wantAck ? INJECT_WAIT_FOR_FINISH : INJECT_ASYNC);
                            } else if (cmd.kind == 3) { // release_all
                                releaseAllStateLocked();
                                ok = true;
                            }
                        }
                    } catch (Throwable ignored) {
                        ok = false;
                    } finally {
                        cmd.ok = ok;
                        if (cmd.latch != null) {
                            cmd.latch.countDown();
                        }
                    }
                }
            } finally {
                releaseAllNow();
                drainPendingWithError();
            }
        }

        private void drainPendingWithError() {
            FastInputCmd rem;
            while ((rem = queue.poll()) != null) {
                rem.ok = false;
                if (rem.latch != null) {
                    rem.latch.countDown();
                }
            }
        }

        private void runNetLoop() {
            byte[] buf = new byte[INPUT_FAST_FRAME_BYTES];
            ByteBuffer bb = ByteBuffer.wrap(buf).order(ByteOrder.BIG_ENDIAN);
            while (running.get()) {
                LocalSocket client;
                try {
                    client = acceptAndAuthBinaryClient(server);
                } catch (IOException e) {
                    if (!running.get()) {
                        break;
                    }
                    continue;
                }
                if (client == null) {
                    continue;
                }
                activeClient = client;
                try {
                    InputStream in = client.getInputStream();
                    OutputStream out = client.getOutputStream();
                    while (running.get()) {
                        if (!readFullyOrEof(in, buf, INPUT_FAST_FRAME_BYTES)) {
                            break;
                        }
                        bb.clear();
                        int kind = bb.get() & 0xFF;
                        int displayId = bb.getInt();
                        int pointerId = bb.getInt();
                        int action = bb.get() & 0xFF;
                        float x = bb.getFloat();
                        float y = bb.getFloat();
                        float pressure = bb.getFloat();
                        int meta = bb.getInt();
                        int flags = bb.getInt();
                        boolean wantAck = (flags & INPUT_FAST_FLAG_NO_ACK) == 0;

                        FastInputCmd cmd = new FastInputCmd(
                                kind, displayId, pointerId, action, x, y, pressure, meta, wantAck);
                        if (!queue.offer(cmd)) {
                            if (!wantAck && kind == 1 && action == 1) {
                                // Drop excess async move frames when saturated.
                                continue;
                            }
                            if (!queue.offer(cmd, 250, TimeUnit.MILLISECONDS)) {
                                if (wantAck) {
                                    out.write(0x01);
                                    out.flush();
                                }
                                continue;
                            }
                        }
                        if (wantAck) {
                            cmd.latch.await();
                            out.write(cmd.ok ? 0x00 : 0x01);
                            out.flush();
                        }
                    }
                } catch (Throwable ignored) {
                } finally {
                    activeClient = null;
                    closeQuietly(client);
                    // Ensure no dangling touch state survives client disconnect, even if the queue is full.
                    releaseAllNow();
                }
            }
        }

        void stop() {
            running.set(false);
            LocalSocket c = activeClient;
            if (c != null) {
                closeQuietly(c);
            }
            try {
                server.close();
            } catch (Throwable ignored) {
            }
            if (inputThread != null) {
                inputThread.interrupt();
            }
            if (netThread != null) {
                netThread.interrupt();
            }
            releaseAllNow();
            synchronized (stateLock) {
                synchronized (activePointerStates) {
                    activePointerStates.removeAll(pointersByDisplay.values());
                }
            }
        }
    }

    private String inputFastStartJson() throws Exception {
        if (controlSocketName == null || controlSocketName.isEmpty()) {
            return errJson("INVALID_STATE", "input_fast_start requires --socket mode.");
        }
        ensureInputManager();
        stopInputFastInternal();
        String sock = controlSocketName + "_input";
        InputFastSession session = new InputFastSession(sock);
        activeInputFastSession = session;
        session.start();
        return "{\"ok\":true,\"socket\":" + jsonStr(sock) + ",\"frame_bytes\":" + INPUT_FAST_FRAME_BYTES + "}";
    }

    private String inputFastStopJson() {
        stopInputFastInternal();
        return "{\"ok\":true,\"stopped\":true}";
    }

    private void stopInputFastInternal() {
        InputFastSession s = activeInputFastSession;
        activeInputFastSession = null;
        if (s != null) {
            s.stop();
        }
    }

    // ------------------------------------------------------------------
    // Rev 4: Native Channel B H.264 Video Streamer (<socket>_video)
    // ------------------------------------------------------------------

    private static final int VIDEO_CODEC_ID_H264 = 0x68323634; // "h264"
    private static final long VIDEO_PTS_FLAG_CONFIG = 1L << 63;
    private static final long VIDEO_PTS_FLAG_KEYFRAME = 1L << 62;
    private static final long VIDEO_RESIZE_SENTINEL = 0xC000_0000_0000_0001L;
    private static final int MAX_VIDEO_QUEUE = 32;

    private static byte[] buildVideoHeaderBytes(int codecId, int width, int height) {
        byte[] b = new byte[12];
        ByteBuffer bb = ByteBuffer.wrap(b).order(ByteOrder.BIG_ENDIAN);
        bb.putInt(codecId);
        bb.putInt(width);
        bb.putInt(height);
        return b;
    }

    private static int parseH264Profile(String profile) {
        if (profile == null || profile.isEmpty() || "baseline".equals(profile)) {
            return MediaCodecInfo.CodecProfileLevel.AVCProfileBaseline; // 1
        }
        if ("main".equals(profile)) {
            return MediaCodecInfo.CodecProfileLevel.AVCProfileMain; // 2
        }
        if ("high".equals(profile)) {
            return MediaCodecInfo.CodecProfileLevel.AVCProfileHigh; // 8
        }
        return -1;
    }

    private static final class VideoPacket {
        final long ptsAndFlags;
        final boolean isConfig;
        final boolean isKeyFrame;
        final byte[] data;

        VideoPacket(long ptsAndFlags, boolean isConfig, boolean isKeyFrame, byte[] data) {
            this.ptsAndFlags = ptsAndFlags;
            this.isConfig = isConfig;
            this.isKeyFrame = isKeyFrame;
            this.data = data;
        }
    }

    /** Non-secure mirror display wrapper (ALWAYS secure=false; never bypasses FLAG_SECURE). */
    private static final class MirrorDisplay {
        final VirtualDisplay virtualDisplay;
        final IBinder scDisplayToken;
        final Method destroyDisplayMethod;

        MirrorDisplay(VirtualDisplay virtualDisplay) {
            this.virtualDisplay = virtualDisplay;
            this.scDisplayToken = null;
            this.destroyDisplayMethod = null;
        }

        MirrorDisplay(IBinder scDisplayToken, Method destroyDisplayMethod) {
            this.virtualDisplay = null;
            this.scDisplayToken = scDisplayToken;
            this.destroyDisplayMethod = destroyDisplayMethod;
        }

        boolean resizeAndSetSurface(int w, int h, int dpi, Surface surface) {
            if (virtualDisplay != null) {
                try {
                    virtualDisplay.resize(w, h, dpi);
                    virtualDisplay.setSurface(surface);
                    return true;
                } catch (Throwable ignored) {
                    return false;
                }
            }
            return false;
        }

        void release() {
            if (virtualDisplay != null) {
                try {
                    virtualDisplay.release();
                } catch (Throwable ignored) {
                }
            }
            if (scDisplayToken != null && destroyDisplayMethod != null) {
                try {
                    destroyDisplayMethod.invoke(null, scDisplayToken);
                } catch (Throwable ignored) {
                }
            }
        }
    }

    private static int[] computeVideoSize(int srcW, int srcH, int maxSize) {
        int w = srcW;
        int h = srcH;
        if (maxSize > 0 && Math.max(w, h) > maxSize) {
            if (w >= h) {
                h = Math.round((float) h * maxSize / (float) w);
                w = maxSize;
            } else {
                w = Math.round((float) w * maxSize / (float) h);
                h = maxSize;
            }
        }
        w = Math.max(64, w & ~15);
        h = Math.max(64, h & ~15);
        return new int[]{w, h};
    }

    private MirrorDisplay createMirrorDisplay(int displayId, int srcW, int srcH, int encW, int encH,
                                              int dpi, int layerStack, Surface surface) throws Exception {
        // Non-secure flags ONLY: never pass VIRTUAL_DISPLAY_FLAG_SECURE or SurfaceControl(..., true).
        int vdFlags = DisplayManager.VIRTUAL_DISPLAY_FLAG_PUBLIC
                | DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR;
        Context shellCtx = createShellContext();
        try {
            VirtualDisplay vd = createVirtualDisplayCompat(
                    shellCtx, "agent-android-video", encW, encH, dpi, surface, vdFlags, displayId);
            if (vd != null) {
                return new MirrorDisplay(vd);
            }
        } catch (Throwable ignored) {
        }

        // Reflection fallback for SurfaceControl (API < 34 or secondary display), ALWAYS secure=false.
        Class<?> scCls = Class.forName("android.view.SurfaceControl");
        Method createDisp = scCls.getDeclaredMethod("createDisplay", String.class, boolean.class);
        createDisp.setAccessible(true);
        IBinder token = (IBinder) createDisp.invoke(null, "agent-android-video", false);
        if (token == null) {
            throw new IllegalStateException("SurfaceControl.createDisplay(false) returned null");
        }
        Method destroyDisp = scCls.getDeclaredMethod("destroyDisplay", IBinder.class);
        destroyDisp.setAccessible(true);
        try {
            Method openTx = scCls.getDeclaredMethod("openTransaction");
            Method closeTx = scCls.getDeclaredMethod("closeTransaction");
            Method setSurface = scCls.getDeclaredMethod("setDisplaySurface", IBinder.class, Surface.class);
            Method setLayerStack = scCls.getDeclaredMethod("setDisplayLayerStack", IBinder.class, int.class);
            Method setProj = scCls.getDeclaredMethod("setDisplayProjection",
                    IBinder.class, int.class, Rect.class, Rect.class);
            openTx.setAccessible(true);
            closeTx.setAccessible(true);
            setSurface.setAccessible(true);
            setLayerStack.setAccessible(true);
            setProj.setAccessible(true);

            openTx.invoke(null);
            try {
                setSurface.invoke(null, token, surface);
                setLayerStack.invoke(null, token, layerStack >= 0 ? layerStack : displayId);
                setProj.invoke(null, token, 0, new Rect(0, 0, srcW, srcH), new Rect(0, 0, encW, encH));
            } finally {
                closeTx.invoke(null);
            }
            return new MirrorDisplay(token, destroyDisp);
        } catch (Throwable t) {
            try {
                destroyDisp.invoke(null, token);
            } catch (Throwable ignored) {
            }
            throw t instanceof Exception ? (Exception) t : new RuntimeException(t);
        }
    }

    private static MediaCodec configureH264Encoder(
            int width, int height, int bitRate, int maxFps, int requestedProfile) throws IOException {
        int level = (width * height <= 1280 * 720)
                ? MediaCodecInfo.CodecProfileLevel.AVCLevel31 // 0x200
                : MediaCodecInfo.CodecProfileLevel.AVCLevel4; // 0x800
        int baseline = MediaCodecInfo.CodecProfileLevel.AVCProfileBaseline;
        int[][] attempts;
        if (requestedProfile > 0 && requestedProfile != baseline) {
            attempts = new int[][]{
                    {requestedProfile, level},
                    {requestedProfile, 0},
                    {baseline, level},
                    {baseline, 0},
                    {0, 0},
            };
        } else {
            attempts = new int[][]{
                    {baseline, level},
                    {baseline, 0},
                    {0, 0},
            };
        }
        RuntimeException lastRt = null;
        for (int[] pair : attempts) {
            MediaCodec codec = MediaCodec.createEncoderByType("video/avc");
            MediaFormat fmt = MediaFormat.createVideoFormat("video/avc", width, height);
            fmt.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface);
            fmt.setInteger(MediaFormat.KEY_BIT_RATE, bitRate);
            fmt.setInteger(MediaFormat.KEY_FRAME_RATE, maxFps);
            fmt.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2);
            // Repeat previous surface frame after 100ms of inactivity so static screens emit keyframes cleanly.
            fmt.setLong(MediaFormat.KEY_REPEAT_PREVIOUS_FRAME_AFTER, 100_000L);
            if (pair[0] > 0) {
                fmt.setInteger(MediaFormat.KEY_PROFILE, pair[0]);
            }
            if (pair[1] > 0) {
                fmt.setInteger(MediaFormat.KEY_LEVEL, pair[1]);
            }
            try {
                codec.configure(fmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
                return codec;
            } catch (RuntimeException re) {
                lastRt = re;
                try {
                    codec.release();
                } catch (Throwable ignored) {
                }
            }
        }
        if (lastRt != null) {
            throw lastRt;
        }
        throw new IOException("Unable to configure video/avc MediaCodec");
    }

    private final class VideoSession {
        final String socketName;
        final int displayId;
        final int maxSize;
        final int bitRate;
        final int maxFps;
        final int dpi;
        final int avcProfile;
        final LocalServerSocket server;
        final AtomicBoolean running = new AtomicBoolean(true);

        final Object queueLock = new Object();
        final ArrayDeque<VideoPacket> queue = new ArrayDeque<>(MAX_VIDEO_QUEUE);
        boolean waitingForIdr = false;
        volatile byte[] lastConfigPacket;
        volatile boolean clientAttached = false;

        volatile int curSrcW;
        volatile int curSrcH;
        volatile int curW;
        volatile int curH;
        volatile int curLayerStack;
        volatile MediaCodec codec;
        volatile Surface inputSurface;
        volatile MirrorDisplay mirrorDisplay;
        volatile LocalSocket activeClient;

        Thread encThread;
        Thread netThread;

        VideoSession(String socketName, int displayId, int maxSize, int bitRate, int maxFps,
                     int srcW, int srcH, int encW, int encH, int dpi, int layerStack, int avcProfile) throws Exception {
            this.socketName = socketName;
            this.displayId = displayId;
            this.maxSize = maxSize;
            this.bitRate = bitRate;
            this.maxFps = maxFps;
            this.curSrcW = srcW;
            this.curSrcH = srcH;
            this.curW = encW;
            this.curH = encH;
            this.dpi = dpi;
            this.curLayerStack = layerStack;
            this.avcProfile = avcProfile;

            this.codec = configureH264Encoder(encW, encH, bitRate, maxFps, avcProfile);
            try {
                this.inputSurface = this.codec.createInputSurface();
                this.mirrorDisplay = createMirrorDisplay(displayId, srcW, srcH, encW, encH, dpi, layerStack, this.inputSurface);
                this.codec.start();
                this.server = new LocalServerSocket(socketName);
            } catch (Throwable t) {
                cleanupMedia();
                throw t instanceof Exception ? (Exception) t : new RuntimeException(t);
            }
        }

        void start() {
            encThread = new Thread(this::runEncodeLoop, "agent-android-video-enc");
            encThread.setDaemon(true);
            encThread.start();

            netThread = new Thread(this::runNetLoop, "agent-android-video-net");
            netThread.setDaemon(true);
            netThread.start();
        }

        void requestSync() {
            MediaCodec c = codec;
            if (c != null && running.get()) {
                try {
                    Bundle b = new Bundle();
                    b.putInt(MediaCodec.PARAMETER_KEY_REQUEST_SYNC_FRAME, 0);
                    c.setParameters(b);
                } catch (Throwable ignored) {
                }
            }
        }

        private void enqueuePacket(VideoPacket pkt) {
            synchronized (queueLock) {
                if (pkt.isConfig && pkt.ptsAndFlags == VIDEO_PTS_FLAG_CONFIG) {
                    lastConfigPacket = pkt.data;
                }
                if (!clientAttached) {
                    return;
                }
                if (pkt.isConfig) {
                    while (queue.size() >= MAX_VIDEO_QUEUE) {
                        boolean removed = false;
                        Iterator<VideoPacket> it = queue.iterator();
                        while (it.hasNext()) {
                            if (!it.next().isConfig) {
                                it.remove();
                                removed = true;
                                break;
                            }
                        }
                        if (!removed) {
                            queue.pollFirst();
                        }
                    }
                    queue.addLast(pkt);
                    queueLock.notifyAll();
                    return;
                }
                if (waitingForIdr) {
                    if (!pkt.isKeyFrame) {
                        return;
                    }
                    waitingForIdr = false;
                }
                if (queue.size() >= MAX_VIDEO_QUEUE) {
                    // Slow host: drop queued non-config packets up to next IDR so encoder never stalls or OOMs.
                    Iterator<VideoPacket> it = queue.iterator();
                    while (it.hasNext()) {
                        if (!it.next().isConfig) {
                            it.remove();
                        }
                    }
                    if (!pkt.isKeyFrame) {
                        waitingForIdr = true;
                        requestSync();
                        return;
                    }
                }
                queue.addLast(pkt);
                queueLock.notifyAll();
            }
        }

        private void maybeHandleDisplayResize() {
            Object info = queryDisplayInfo(displayId);
            if (info == null) {
                return;
            }
            int newSrcW = intField(info, "logicalWidth", 0);
            int newSrcH = intField(info, "logicalHeight", 0);
            int newLayerStack = intField(info, "layerStack", curLayerStack);
            if (newSrcW <= 0 || newSrcH <= 0) {
                return;
            }
            int[] nextEnc = computeVideoSize(newSrcW, newSrcH, maxSize);
            if (newSrcW == curSrcW && newSrcH == curSrcH && nextEnc[0] == curW && nextEnc[1] == curH) {
                return;
            }
            // Orientation or resolution changed: restart encoder cleanly.
            MediaCodec oldCodec = codec;
            Surface oldSurface = inputSurface;
            codec = null;
            inputSurface = null;
            if (oldCodec != null) {
                try {
                    oldCodec.stop();
                } catch (Throwable ignored) {
                }
                try {
                    oldCodec.release();
                } catch (Throwable ignored) {
                }
            }
            MediaCodec nextCodec = null;
            Surface nextSurface = null;
            boolean committed = false;
            try {
                nextCodec = configureH264Encoder(nextEnc[0], nextEnc[1], bitRate, maxFps, avcProfile);
                nextSurface = nextCodec.createInputSurface();
                if (mirrorDisplay == null || !mirrorDisplay.resizeAndSetSurface(nextEnc[0], nextEnc[1], dpi, nextSurface)) {
                    if (mirrorDisplay != null) {
                        mirrorDisplay.release();
                        mirrorDisplay = null;
                    }
                    mirrorDisplay = createMirrorDisplay(
                            displayId, newSrcW, newSrcH, nextEnc[0], nextEnc[1], dpi, newLayerStack, nextSurface);
                }
                nextCodec.start();
                codec = nextCodec;
                inputSurface = nextSurface;
                committed = true;
                curSrcW = newSrcW;
                curSrcH = newSrcH;
                curW = nextEnc[0];
                curH = nextEnc[1];
                curLayerStack = newLayerStack;
                byte[] resizePayload = buildVideoHeaderBytes(VIDEO_CODEC_ID_H264, nextEnc[0], nextEnc[1]);
                synchronized (queueLock) {
                    lastConfigPacket = null;
                    waitingForIdr = false;
                    queue.clear();
                    if (clientAttached) {
                        // In-band resize/config meta packet precedes new SPS/PPS/IDR so HelperVideoClient updates live dimensions.
                        queue.addLast(new VideoPacket(VIDEO_RESIZE_SENTINEL, true, true, resizePayload));
                        queueLock.notifyAll();
                    }
                }
            } catch (Throwable ignored) {
                running.set(false);
            } finally {
                if (!committed) {
                    if (nextCodec != null) {
                        try {
                            nextCodec.stop();
                        } catch (Throwable ignored) {
                        }
                        try {
                            nextCodec.release();
                        } catch (Throwable ignored) {
                        }
                    }
                    if (nextSurface != null) {
                        try {
                            nextSurface.release();
                        } catch (Throwable ignored) {
                        }
                    }
                }
                if (oldSurface != null) {
                    try {
                        oldSurface.release();
                    } catch (Throwable ignored) {
                    }
                }
            }
        }

        private void runEncodeLoop() {
            MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
            long lastGeometryCheckMs = SystemClock.uptimeMillis();
            while (running.get()) {
                long now = SystemClock.uptimeMillis();
                if (now - lastGeometryCheckMs >= 500L) {
                    lastGeometryCheckMs = now;
                    maybeHandleDisplayResize();
                }
                MediaCodec c = codec;
                if (c == null) {
                    break;
                }
                try {
                    int outIdx = c.dequeueOutputBuffer(info, 10_000L);
                    if (outIdx >= 0) {
                        try {
                            if (info.size > 0) {
                                ByteBuffer outBuf = c.getOutputBuffer(outIdx);
                                if (outBuf != null) {
                                    byte[] data = new byte[info.size];
                                    outBuf.position(info.offset);
                                    outBuf.limit(info.offset + info.size);
                                    outBuf.get(data);
                                    boolean isConfig = (info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0;
                                    boolean isKey = (info.flags & MediaCodec.BUFFER_FLAG_KEY_FRAME) != 0;
                                    long ptsFlags;
                                    if (isConfig) {
                                        ptsFlags = VIDEO_PTS_FLAG_CONFIG;
                                    } else {
                                        ptsFlags = (info.presentationTimeUs & 0x3FFF_FFFF_FFFF_FFFFL)
                                                | (isKey ? VIDEO_PTS_FLAG_KEYFRAME : 0L);
                                    }
                                    enqueuePacket(new VideoPacket(ptsFlags, isConfig, isKey, data));
                                }
                            }
                        } finally {
                            c.releaseOutputBuffer(outIdx, false);
                        }
                        if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                            break;
                        }
                    }
                } catch (Throwable t) {
                    if (!running.get()) {
                        break;
                    }
                    try {
                        Thread.sleep(20);
                    } catch (InterruptedException ie) {
                        break;
                    }
                }
            }
        }

        private boolean startsWithBytes(byte[] data, byte[] prefix) {
            if (prefix == null || prefix.length == 0 || data == null || data.length < prefix.length) {
                return false;
            }
            for (int i = 0; i < prefix.length; i++) {
                if (data[i] != prefix[i]) {
                    return false;
                }
            }
            return true;
        }

        private void runNetLoop() {
            while (running.get()) {
                LocalSocket client;
                try {
                    client = acceptAndAuthBinaryClient(server);
                } catch (IOException e) {
                    if (!running.get()) {
                        break;
                    }
                    continue;
                }
                if (client == null) {
                    continue;
                }
                activeClient = client;
                int initW;
                int initH;
                byte[] cfg;
                synchronized (queueLock) {
                    queue.clear();
                    waitingForIdr = false;
                    clientAttached = true;
                    initW = curW;
                    initH = curH;
                    cfg = lastConfigPacket;
                }
                try {
                    // Prevent half-open socket deadlocks / DMA-BUF leaks on abrupt USB disconnect
                    // (LocalSocket.setSoTimeout sets both SO_RCVTIMEO and SO_SNDTIMEO on Android).
                    client.setSoTimeout(STREAM_SOCKET_TIMEOUT_MS);
                    OutputStream out = client.getOutputStream();
                    byte[] hdr12 = new byte[12];
                    // 12-byte stream header: codec_id ("h264" u32 BE) + width (u32 BE) + height (u32 BE).
                    putIntBE(hdr12, 0, VIDEO_CODEC_ID_H264);
                    putIntBE(hdr12, 4, initW);
                    putIntBE(hdr12, 8, initH);
                    out.write(hdr12, 0, 12);
                    if (cfg != null && cfg.length > 0) {
                        putLongBE(hdr12, 0, VIDEO_PTS_FLAG_CONFIG);
                        putIntBE(hdr12, 8, cfg.length);
                        out.write(hdr12, 0, 12);
                        out.write(cfg);
                    }
                    out.flush();
                    requestSync();

                    while (running.get()) {
                        VideoPacket pkt;
                        byte[] keyCfg = null;
                        synchronized (queueLock) {
                            while (running.get() && queue.isEmpty()) {
                                queueLock.wait(250);
                            }
                            pkt = queue.pollFirst();
                            if (pkt != null && pkt.isKeyFrame && !pkt.isConfig) {
                                keyCfg = lastConfigPacket;
                            }
                        }
                        if (pkt == null) {
                            continue;
                        }
                        boolean prependCfg = keyCfg != null && keyCfg.length > 0
                                && !startsWithBytes(pkt.data, keyCfg);
                        int totalLen = pkt.data.length + (prependCfg ? keyCfg.length : 0);
                        putLongBE(hdr12, 0, pkt.ptsAndFlags);
                        putIntBE(hdr12, 8, totalLen);
                        out.write(hdr12, 0, 12);
                        if (prependCfg) {
                            out.write(keyCfg);
                        }
                        out.write(pkt.data);
                        out.flush();
                    }
                } catch (Throwable ignored) {
                } finally {
                    synchronized (queueLock) {
                        clientAttached = false;
                        queue.clear();
                    }
                    activeClient = null;
                    closeQuietly(client);
                }
            }
        }

        private void cleanupMedia() {
            MirrorDisplay md = mirrorDisplay;
            mirrorDisplay = null;
            if (md != null) {
                md.release();
            }
            MediaCodec c = codec;
            codec = null;
            if (c != null) {
                try {
                    c.stop();
                } catch (Throwable ignored) {
                }
                try {
                    c.release();
                } catch (Throwable ignored) {
                }
            }
            Surface s = inputSurface;
            inputSurface = null;
            if (s != null) {
                try {
                    s.release();
                } catch (Throwable ignored) {
                }
            }
        }

        void stop() {
            running.set(false);
            synchronized (queueLock) {
                queueLock.notifyAll();
            }
            LocalSocket c = activeClient;
            if (c != null) {
                closeQuietly(c);
            }
            try {
                server.close();
            } catch (Throwable ignored) {
            }
            if (encThread != null) {
                encThread.interrupt();
                try {
                    encThread.join(500);
                } catch (InterruptedException ignored) {
                }
            }
            if (netThread != null) {
                netThread.interrupt();
            }
            cleanupMedia();
        }
    }

    private String videoStreamStartJson(String payload) throws Exception {
        if (controlSocketName == null || controlSocketName.isEmpty()) {
            return errJson("INVALID_STATE", "video_stream_start requires --socket mode.");
        }
        int displayId = 0;
        int maxSize = 1280;
        int bitRate = 4_000_000;
        int maxFps = 30;
        String profile = "baseline";
        if (payload != null && !payload.trim().isEmpty()) {
            JSONObject obj = new JSONObject(payload.trim());
            if (obj.has("display_id") && !obj.isNull("display_id")) {
                displayId = obj.getInt("display_id");
            } else if (obj.has("displayId") && !obj.isNull("displayId")) {
                displayId = obj.getInt("displayId");
            }
            if (obj.has("max_size") && !obj.isNull("max_size")) {
                maxSize = obj.getInt("max_size");
            } else if (obj.has("maxSize") && !obj.isNull("maxSize")) {
                maxSize = obj.getInt("maxSize");
            }
            if (obj.has("bit_rate") && !obj.isNull("bit_rate")) {
                bitRate = obj.getInt("bit_rate");
            } else if (obj.has("bitrate") && !obj.isNull("bitrate")) {
                bitRate = obj.getInt("bitrate");
            } else if (obj.has("bitRate") && !obj.isNull("bitRate")) {
                bitRate = obj.getInt("bitRate");
            }
            if (obj.has("max_fps") && !obj.isNull("max_fps")) {
                maxFps = obj.getInt("max_fps");
            } else if (obj.has("maxFps") && !obj.isNull("maxFps")) {
                maxFps = obj.getInt("maxFps");
            } else if (obj.has("fps") && !obj.isNull("fps")) {
                maxFps = obj.getInt("fps");
            }
            if (obj.has("profile") && !obj.isNull("profile")) {
                String p = obj.optString("profile", "baseline").trim().toLowerCase(Locale.ROOT);
                if (!p.isEmpty()) {
                    profile = p;
                }
            }
        }
        int avcProfile = parseH264Profile(profile);
        if (avcProfile < 0) {
            return errJson("INVALID_ARGS", "Unsupported H.264 profile: " + profile + " (expected baseline|main|high)");
        }
        if (displayId < 0) {
            return errJson("INVALID_ARGS", "display_id must be >= 0");
        }
        if (maxSize > 0) {
            maxSize = Math.max(240, Math.min(4096, maxSize));
        }
        bitRate = Math.max(100_000, Math.min(50_000_000, bitRate));
        maxFps = Math.max(1, Math.min(120, maxFps));

        int srcW = 0;
        int srcH = 0;
        int dpi = 320;
        int layerStack = displayId;
        Object info = queryDisplayInfo(displayId);
        if (info != null) {
            srcW = intField(info, "logicalWidth", 0);
            srcH = intField(info, "logicalHeight", 0);
            dpi = Math.max(120, intField(info, "logicalDensityDpi", 320));
            layerStack = intField(info, "layerStack", displayId);
        } else {
            VirtualDisplayEntry vd = virtualDisplays.get(displayId);
            if (vd != null) {
                srcW = vd.width;
                srcH = vd.height;
            }
        }
        if (srcW <= 0 || srcH <= 0) {
            return errJson("DISPLAY_NOT_FOUND", "Unable to query dimensions for display " + displayId);
        }

        int[] enc = computeVideoSize(srcW, srcH, maxSize);
        stopVideoStreamInternal();
        String sock = controlSocketName + "_video";
        VideoSession session = new VideoSession(
                sock, displayId, maxSize, bitRate, maxFps, srcW, srcH, enc[0], enc[1], dpi, layerStack, avcProfile);
        activeVideoSession = session;
        session.start();
        return "{\"ok\":true,\"socket\":" + jsonStr(sock) + ",\"width\":" + enc[0]
                + ",\"height\":" + enc[1] + ",\"max_fps\":" + maxFps + ",\"bit_rate\":" + bitRate
                + ",\"display_id\":" + displayId + ",\"profile\":" + jsonStr(profile) + "}";
    }

    private String videoStreamStopJson() {
        stopVideoStreamInternal();
        return "{\"ok\":true,\"stopped\":true}";
    }

    private String videoRequestSyncJson() {
        VideoSession s = activeVideoSession;
        if (s == null || !s.running.get()) {
            return errJson("VIDEO_NOT_RUNNING", "No active video stream.");
        }
        s.requestSync();
        return "{\"ok\":true,\"sync_requested\":true}";
    }

    private void stopVideoStreamInternal() {
        VideoSession s = activeVideoSession;
        activeVideoSession = null;
        if (s != null) {
            s.stop();
        }
    }

    // ------------------------------------------------------------------
    // Rev 4: Native Audio Streamer (<socket>_audio, API 30+)
    // ------------------------------------------------------------------

    private static final int AUDIO_CODEC_RAW = 0x72617720; // "raw "

    private AudioRecord createAudioRecord(int sampleRate, int channels, String source) throws Exception {
        int chMask = (channels == 2) ? AudioFormat.CHANNEL_IN_STEREO : AudioFormat.CHANNEL_IN_MONO;
        int minBuf = AudioRecord.getMinBufferSize(sampleRate, chMask, AudioFormat.ENCODING_PCM_16BIT);
        int bufSize = Math.max(minBuf > 0 ? minBuf * 2 : 8192, sampleRate * channels * 2 / 5);
        int audioSource = "mic".equalsIgnoreCase(source)
                ? MediaRecorder.AudioSource.MIC
                : MediaRecorder.AudioSource.REMOTE_SUBMIX;

        AudioFormat fmt = new AudioFormat.Builder()
                .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                .setSampleRate(sampleRate)
                .setChannelMask(chMask)
                .build();

        AudioRecord.Builder builder = new AudioRecord.Builder()
                .setAudioSource(audioSource)
                .setAudioFormat(fmt)
                .setBufferSizeInBytes(bufSize);

        if (Build.VERSION.SDK_INT >= 31) {
            try {
                Method setCtx = AudioRecord.Builder.class.getMethod("setContext", Context.class);
                setCtx.invoke(builder, createShellContext());
            } catch (Throwable ignored) {
            }
        }
        AudioRecord rec = builder.build();
        if (rec.getState() != AudioRecord.STATE_INITIALIZED) {
            rec.release();
            throw new IllegalStateException("AudioRecord failed to initialize (source=" + source + ")");
        }
        return rec;
    }

    private final class AudioSession {
        final String socketName;
        final int sampleRate;
        final int channels;
        final String source;
        final AudioRecord record;
        final LocalServerSocket server;
        final AtomicBoolean running = new AtomicBoolean(true);
        volatile LocalSocket activeClient;
        Thread workerThread;

        AudioSession(String socketName, int sampleRate, int channels, String source, AudioRecord record)
                throws IOException {
            this.socketName = socketName;
            this.sampleRate = sampleRate;
            this.channels = channels;
            this.source = source;
            this.record = record;
            this.server = new LocalServerSocket(socketName);
        }

        void start() {
            workerThread = new Thread(this::runLoop, "agent-android-audio");
            workerThread.setDaemon(true);
            workerThread.start();
        }

        private void runLoop() {
            // ~20ms PCM chunk buffer
            int chunkBytes = Math.max(1024, (sampleRate / 50) * channels * 2);
            byte[] buf = new byte[chunkBytes];
            try {
                while (running.get()) {
                    LocalSocket client;
                    try {
                        client = acceptAndAuthBinaryClient(server);
                    } catch (IOException e) {
                        if (!running.get()) {
                            break;
                        }
                        continue;
                    }
                    if (client == null) {
                        continue;
                    }
                    activeClient = client;
                    try {
                        // Prevent half-open socket deadlocks on abrupt USB disconnect (sets SO_SNDTIMEO = 5s).
                        client.setSoTimeout(STREAM_SOCKET_TIMEOUT_MS);
                        record.startRecording();
                        OutputStream out = client.getOutputStream();
                        byte[] hdr12 = new byte[12];
                        // 12-byte header: codec ("raw " u32 BE) + sample_rate (u32 BE) + channels (u32 BE).
                        putIntBE(hdr12, 0, AUDIO_CODEC_RAW);
                        putIntBE(hdr12, 4, sampleRate);
                        putIntBE(hdr12, 8, channels);
                        out.write(hdr12, 0, 12);
                        out.flush();

                        while (running.get()) {
                            int n = record.read(buf, 0, buf.length);
                            if (n > 0) {
                                putIntBE(hdr12, 0, n);
                                out.write(hdr12, 0, 4);
                                out.write(buf, 0, n);
                                out.flush();
                            } else if (n < 0) {
                                break;
                            }
                        }
                    } catch (Throwable ignored) {
                    } finally {
                        try {
                            if (record.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) {
                                record.stop();
                            }
                        } catch (Throwable ignored) {
                        }
                        activeClient = null;
                        closeQuietly(client);
                    }
                }
            } finally {
                try {
                    record.release();
                } catch (Throwable ignored) {
                }
            }
        }

        void stop() {
            running.set(false);
            LocalSocket c = activeClient;
            if (c != null) {
                closeQuietly(c);
            }
            try {
                server.close();
            } catch (Throwable ignored) {
            }
            try {
                if (record.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) {
                    record.stop();
                }
            } catch (Throwable ignored) {
            }
            if (workerThread != null) {
                workerThread.interrupt();
                try {
                    workerThread.join(500);
                } catch (InterruptedException ignored) {
                }
            }
            try {
                record.release();
            } catch (Throwable ignored) {
            }
        }
    }

    private String audioStreamStartJson(String payload) {
        if (Build.VERSION.SDK_INT < 30) {
            return errJson("AUDIO_UNSUPPORTED", "Requires Android 11+ (API 30+)");
        }
        if (controlSocketName == null || controlSocketName.isEmpty()) {
            return errJson("INVALID_STATE", "audio_stream_start requires --socket mode.");
        }
        int sampleRate = 48000;
        int channels = 1;
        String source = "playback";
        if (payload != null && !payload.trim().isEmpty()) {
            try {
                JSONObject obj = new JSONObject(payload.trim());
                if (obj.has("sample_rate") && !obj.isNull("sample_rate")) {
                    sampleRate = obj.getInt("sample_rate");
                } else if (obj.has("sampleRate") && !obj.isNull("sampleRate")) {
                    sampleRate = obj.getInt("sampleRate");
                }
                if (obj.has("channels") && !obj.isNull("channels")) {
                    channels = obj.getInt("channels");
                }
                if (obj.has("source") && !obj.isNull("source")) {
                    source = obj.getString("source");
                }
            } catch (Throwable t) {
                return errJson("INVALID_ARGS", "Invalid JSON for audio_stream_start: " + t.getMessage());
            }
        }
        if (sampleRate != 16000 && sampleRate != 48000) {
            sampleRate = Math.max(8000, Math.min(48000, sampleRate));
        }
        if (channels != 1 && channels != 2) {
            return errJson("INVALID_ARGS", "channels must be 1 or 2");
        }
        if (!"playback".equalsIgnoreCase(source) && !"mic".equalsIgnoreCase(source)) {
            return errJson("INVALID_ARGS", "source must be `playback` or `mic`");
        }

        stopAudioStreamInternal();
        AudioRecord rec = null;
        try {
            rec = createAudioRecord(sampleRate, channels, source);
            String sock = controlSocketName + "_audio";
            AudioSession session = new AudioSession(sock, sampleRate, channels, source, rec);
            rec = null; // owned by session now
            activeAudioSession = session;
            session.start();
            return "{\"ok\":true,\"socket\":" + jsonStr(sock) + ",\"sample_rate\":" + sampleRate
                    + ",\"channels\":" + channels + ",\"bits\":16,\"source\":" + jsonStr(source) + "}";
        } catch (Throwable t) {
            if (rec != null) {
                try {
                    rec.release();
                } catch (Throwable ignored) {
                }
            }
            Throwable root = unwrap(t);
            return errJson("AUDIO_CAPTURE_DENIED", root.getClass().getSimpleName() + ": " + root.getMessage());
        }
    }

    private String audioStreamStopJson() {
        stopAudioStreamInternal();
        return "{\"ok\":true,\"stopped\":true}";
    }

    private void stopAudioStreamInternal() {
        AudioSession s = activeAudioSession;
        activeAudioSession = null;
        if (s != null) {
            s.stop();
        }
    }

    // ------------------------------------------------------------------
    // Rev 4: Physical /dev/uhid Virtual Keyboard & Mouse (UhidManager)
    // ------------------------------------------------------------------

    private static final int UHID_DESTROY = 1;
    private static final int UHID_START = 2;
    private static final int UHID_CREATE2 = 11;
    private static final int UHID_INPUT2 = 12;
    private static final int UHID_EVENT_SIZE = 4380; // sizeof(struct uhid_event)

    // Standard 8-byte USB Boot HID keyboard descriptor.
    private static final byte[] HID_KEYBOARD_REPORT_DESC = new byte[]{
        0x05, 0x01,             // Usage Page (Generic Desktop)
        0x09, 0x06,             // Usage (Keyboard)
        (byte) 0xA1, 0x01,      // Collection (Application)
        0x05, 0x07,             //   Usage Page (Key Codes)
        0x19, (byte) 0xE0,      //   Usage Minimum (224)
        0x29, (byte) 0xE7,      //   Usage Maximum (231)
        0x15, 0x00,             //   Logical Minimum (0)
        0x25, 0x01,             //   Logical Maximum (1)
        0x75, 0x01,             //   Report Size (1)
        (byte) 0x95, 0x08,      //   Report Count (8)
        (byte) 0x81, 0x02,      //   Input (Data, Variable, Absolute) - Modifier byte
        (byte) 0x95, 0x01,      //   Report Count (1)
        0x75, 0x08,             //   Report Size (8)
        (byte) 0x81, 0x01,      //   Input (Constant) - Reserved byte
        (byte) 0x95, 0x06,      //   Report Count (6)
        0x75, 0x08,             //   Report Size (8)
        0x15, 0x00,             //   Logical Minimum (0)
        0x26, (byte) 0xFF, 0x00,//   Logical Maximum (255)
        0x05, 0x07,             //   Usage Page (Key Codes)
        0x19, 0x00,             //   Usage Minimum (0)
        0x2A, (byte) 0xFF, 0x00,//   Usage Maximum (255)
        (byte) 0x81, 0x00,      //   Input (Data, Array) - 6 keycode bytes
        (byte) 0xC0             // End Collection
    };

    // Standard 5-byte relative mouse + vertical wheel + horizontal pan descriptor.
    private static final byte[] HID_MOUSE_REPORT_DESC = new byte[]{
        0x05, 0x01,             // Usage Page (Generic Desktop)
        0x09, 0x02,             // Usage (Mouse)
        (byte) 0xA1, 0x01,      // Collection (Application)
        0x09, 0x01,             //   Usage (Pointer)
        (byte) 0xA1, 0x00,      //   Collection (Physical)
        0x05, 0x09,             //     Usage Page (Buttons)
        0x19, 0x01,             //     Usage Minimum (1)
        0x29, 0x05,             //     Usage Maximum (5)
        0x15, 0x00,             //     Logical Minimum (0)
        0x25, 0x01,             //     Logical Maximum (1)
        (byte) 0x95, 0x05,      //     Report Count (5)
        0x75, 0x01,             //     Report Size (1)
        (byte) 0x81, 0x02,      //     Input (Data, Variable, Absolute) - 5 buttons
        (byte) 0x95, 0x01,      //     Report Count (1)
        0x75, 0x03,             //     Report Size (3)
        (byte) 0x81, 0x01,      //     Input (Constant) - 3-bit padding
        0x05, 0x01,             //     Usage Page (Generic Desktop)
        0x09, 0x30,             //     Usage (X)
        0x09, 0x31,             //     Usage (Y)
        0x09, 0x38,             //     Usage (Wheel)
        0x15, (byte) 0x81,      //     Logical Minimum (-127)
        0x25, 0x7F,             //     Logical Maximum (127)
        0x75, 0x08,             //     Report Size (8)
        (byte) 0x95, 0x03,      //     Report Count (3)
        (byte) 0x81, 0x06,      //     Input (Data, Variable, Relative) - dx, dy, wheel
        0x05, 0x0C,             //     Usage Page (Consumer)
        0x0A, 0x38, 0x02,       //     Usage (AC Pan)
        0x15, (byte) 0x81,      //     Logical Minimum (-127)
        0x25, 0x7F,             //     Logical Maximum (127)
        0x75, 0x08,             //     Report Size (8)
        (byte) 0x95, 0x01,      //     Report Count (1)
        (byte) 0x81, 0x06,      //     Input (Data, Variable, Relative) - pan
        (byte) 0xC0,            //   End Collection
        (byte) 0xC0             // End Collection
    };

    private static boolean probeUhidAvailable() {
        FileDescriptor fd = null;
        try {
            if (!Os.access("/dev/uhid", OsConstants.R_OK | OsConstants.W_OK)) {
                return false;
            }
            fd = Os.open("/dev/uhid", OsConstants.O_RDWR | OsConstants.O_NONBLOCK, 0);
            return fd != null && fd.valid();
        } catch (Throwable ignored) {
            return false;
        } finally {
            if (fd != null) {
                try {
                    Os.close(fd);
                } catch (Throwable ignored) {
                }
            }
        }
    }

    private static final class UhidDeviceEntry {
        final int id;
        final String kind;
        final String phys;
        final FileDescriptor fd;
        boolean associatedDisplay;

        UhidDeviceEntry(int id, String kind, String phys, FileDescriptor fd) {
            this.id = id;
            this.kind = kind;
            this.phys = phys;
            this.fd = fd;
        }
    }

    private final class UhidManager {
        private final Map<Integer, UhidDeviceEntry> devices = new HashMap<>();

        synchronized UhidDeviceEntry create(int id, String kind, String name, String displayUniqueId)
                throws Exception {
            destroy(id);
            byte[] desc;
            if ("keyboard".equalsIgnoreCase(kind)) {
                desc = HID_KEYBOARD_REPORT_DESC;
            } else if ("mouse".equalsIgnoreCase(kind)) {
                desc = HID_MOUSE_REPORT_DESC;
            } else {
                throw new IllegalArgumentException("Unsupported UHID kind: " + kind);
            }
            FileDescriptor fd = Os.open("/dev/uhid", OsConstants.O_RDWR, 0);
            String phys = "agent-android-uhid-" + id;
            try {
                byte[] ev = new byte[UHID_EVENT_SIZE];
                ByteBuffer bb = ByteBuffer.wrap(ev).order(ByteOrder.nativeOrder());
                bb.putInt(0, UHID_CREATE2);
                byte[] nameBytes = (name != null && !name.isEmpty() ? name : "agent-android-" + kind)
                        .getBytes(StandardCharsets.UTF_8);
                int nameLen = Math.min(127, nameBytes.length);
                System.arraycopy(nameBytes, 0, ev, 4, nameLen);
                byte[] physBytes = phys.getBytes(StandardCharsets.UTF_8);
                System.arraycopy(physBytes, 0, ev, 4 + 128, Math.min(63, physBytes.length));
                bb.putShort(4 + 256, (short) desc.length);
                bb.putShort(4 + 258, (short) 0x06); // BUS_VIRTUAL
                bb.putInt(4 + 260, 0x18D1);         // vendor
                bb.putInt(4 + 264, 0x4EE1);         // product
                bb.putInt(4 + 268, 1);              // version
                bb.putInt(4 + 272, 0);              // country
                System.arraycopy(desc, 0, ev, 4 + 276, desc.length);
                writeAllFd(fd, ev);
                waitForUhidStart(fd, 250L);

                UhidDeviceEntry entry = new UhidDeviceEntry(id, kind.toLowerCase(Locale.ROOT), phys, fd);
                if (Build.VERSION.SDK_INT >= 35 && displayUniqueId != null && !displayUniqueId.isEmpty()) {
                    entry.associatedDisplay = tryAssociateUniqueId(phys, displayUniqueId, true);
                }
                devices.put(id, entry);
                return entry;
            } catch (Throwable t) {
                try {
                    Os.close(fd);
                } catch (Throwable ignored) {
                }
                throw t instanceof Exception ? (Exception) t : new RuntimeException(t);
            }
        }

        synchronized void sendInput(int id, byte[] report) throws Exception {
            UhidDeviceEntry entry = devices.get(id);
            if (entry == null) {
                throw new IllegalStateException("UHID device not found: " + id);
            }
            if (report.length == 0 || report.length > 4096) {
                throw new IllegalArgumentException("Invalid UHID report length: " + report.length);
            }
            byte[] ev = new byte[UHID_EVENT_SIZE];
            ByteBuffer bb = ByteBuffer.wrap(ev).order(ByteOrder.nativeOrder());
            bb.putInt(0, UHID_INPUT2);
            bb.putShort(4, (short) report.length);
            System.arraycopy(report, 0, ev, 6, report.length);
            writeAllFd(entry.fd, ev);
        }

        synchronized boolean destroy(int id) {
            UhidDeviceEntry entry = devices.remove(id);
            if (entry == null) {
                return false;
            }
            closeEntry(entry);
            return true;
        }

        synchronized int destroyAll() {
            int n = devices.size();
            for (UhidDeviceEntry entry : devices.values()) {
                closeEntry(entry);
            }
            devices.clear();
            return n;
        }

        private void waitForUhidStart(FileDescriptor fd, long timeoutMs) {
            long deadline = SystemClock.uptimeMillis() + timeoutMs;
            byte[] resp = new byte[UHID_EVENT_SIZE];
            while (true) {
                long rem = deadline - SystemClock.uptimeMillis();
                if (rem <= 0L) {
                    return;
                }
                try {
                    StructPollfd pfd = new StructPollfd();
                    pfd.fd = fd;
                    pfd.events = (short) OsConstants.POLLIN;
                    int ready = Os.poll(new StructPollfd[]{pfd}, (int) Math.min(rem, 50L));
                    if (ready <= 0 || (pfd.revents & OsConstants.POLLIN) == 0) {
                        continue;
                    }
                    int n = Os.read(fd, resp, 0, resp.length);
                    if (n >= 4) {
                        int evType = ByteBuffer.wrap(resp, 0, 4).order(ByteOrder.nativeOrder()).getInt();
                        if (evType == UHID_START) {
                            return;
                        }
                    }
                } catch (Throwable ignored) {
                    return;
                }
            }
        }

        private void closeEntry(UhidDeviceEntry entry) {
            if (entry.associatedDisplay) {
                tryAssociateUniqueId(entry.phys, null, false);
            }
            try {
                byte[] ev = new byte[UHID_EVENT_SIZE];
                ByteBuffer.wrap(ev).order(ByteOrder.nativeOrder()).putInt(0, UHID_DESTROY);
                writeAllFd(entry.fd, ev);
            } catch (Throwable ignored) {
            }
            try {
                Os.close(entry.fd);
            } catch (Throwable ignored) {
            }
        }

        private boolean tryAssociateUniqueId(String phys, String uniqueId, boolean add) {
            try {
                ensureInputManager();
                if (inputManager == null) {
                    return false;
                }
                if (add) {
                    Method m = inputManager.getClass().getMethod("addUniqueIdAssociationByPort",
                            String.class, String.class);
                    m.invoke(inputManager, phys, uniqueId);
                    return true;
                } else {
                    Method m = inputManager.getClass().getMethod("removeUniqueIdAssociationByPort", String.class);
                    m.invoke(inputManager, phys);
                    return true;
                }
            } catch (Throwable ignored) {
                return false;
            }
        }
    }

    private static void writeAllFd(FileDescriptor fd, byte[] buf) throws Exception {
        int off = 0;
        while (off < buf.length) {
            int n = Os.write(fd, buf, off, buf.length - off);
            if (n <= 0) {
                throw new IOException("Short write to /dev/uhid");
            }
            off += n;
        }
    }

    private String uhidCreateJson(String payload) {
        try {
            JSONObject obj = payload != null && !payload.trim().isEmpty()
                    ? new JSONObject(payload.trim())
                    : new JSONObject();
            int id = obj.optInt("id", 1);
            String kind = obj.optString("kind", "keyboard");
            String name = obj.optString("name", "");
            String uniqueId = obj.optString("display_unique_id", "");
            if (uniqueId.isEmpty() && obj.has("display_id") && !obj.isNull("display_id")) {
                Object info = queryDisplayInfo(obj.getInt("display_id"));
                if (info != null) {
                    uniqueId = stringField(info, "uniqueId");
                }
            }
            UhidDeviceEntry entry = uhidManager.create(id, kind, name, uniqueId);
            return "{\"ok\":true,\"id\":" + entry.id + ",\"kind\":" + jsonStr(entry.kind)
                    + ",\"phys\":" + jsonStr(entry.phys) + "}";
        } catch (IllegalArgumentException iae) {
            return errJson("INVALID_ARGS", iae.getMessage());
        } catch (Throwable t) {
            Throwable root = unwrap(t);
            if (root instanceof ErrnoException || root instanceof SecurityException) {
                return errJson("UHID_UNAVAILABLE", "Cannot open/create /dev/uhid: " + root.getMessage());
            }
            return errJson("UHID_UNAVAILABLE", root.getClass().getSimpleName() + ": " + root.getMessage());
        }
    }

    private String uhidInputJson(String payload) {
        try {
            if (payload == null || payload.trim().isEmpty()) {
                return errJson("INVALID_ARGS", "uhid_input requires JSON `{id, hex}`");
            }
            JSONObject obj = new JSONObject(payload.trim());
            int id = obj.optInt("id", 1);
            byte[] report;
            if (obj.has("hex") && !obj.isNull("hex")) {
                report = decodeHex(obj.getString("hex"));
            } else if (obj.has("report_b64") && !obj.isNull("report_b64")) {
                report = Base64.decode(obj.getString("report_b64"), Base64.DEFAULT);
            } else {
                return errJson("INVALID_ARGS", "uhid_input requires `hex` report bytes");
            }
            uhidManager.sendInput(id, report);
            return "{\"ok\":true,\"id\":" + id + ",\"bytes\":" + report.length + "}";
        } catch (IllegalArgumentException iae) {
            return errJson("INVALID_ARGS", iae.getMessage());
        } catch (IllegalStateException ise) {
            return errJson("UHID_NOT_FOUND", ise.getMessage());
        } catch (Throwable t) {
            Throwable root = unwrap(t);
            return errJson("UHID_UNAVAILABLE", root.getClass().getSimpleName() + ": " + root.getMessage());
        }
    }

    private String uhidDestroyJson(String payload) {
        if (payload != null && !payload.trim().isEmpty()) {
            String t = payload.trim();
            if (t.startsWith("{")) {
                try {
                    JSONObject obj = new JSONObject(t);
                    if (obj.optBoolean("all", false)) {
                        uhidManager.destroyAll();
                        return "{\"ok\":true,\"destroyed_all\":true}";
                    }
                    int id = obj.optInt("id", 1);
                    boolean removed = uhidManager.destroy(id);
                    return "{\"ok\":true,\"id\":" + id + ",\"destroyed\":" + removed + "}";
                } catch (Throwable e) {
                    return errJson("INVALID_ARGS", e.getMessage());
                }
            }
            try {
                int id = Integer.parseInt(t);
                boolean removed = uhidManager.destroy(id);
                return "{\"ok\":true,\"id\":" + id + ",\"destroyed\":" + removed + "}";
            } catch (NumberFormatException e) {
                return errJson("INVALID_ARGS", "Invalid id for uhid_destroy");
            }
        }
        uhidManager.destroyAll();
        return "{\"ok\":true,\"destroyed_all\":true}";
    }

    private String releaseAllJson() {
        releaseEpoch.incrementAndGet();
        int releasedPointers = 0;
        int releasedKeys = 0;
        InputFastSession ifs = activeInputFastSession;
        if (ifs != null) {
            int[] counts = ifs.releaseAllNow();
            releasedPointers += counts[0];
            releasedKeys += counts[1];
        }
        List<PointersState> statesCopy;
        synchronized (activePointerStates) {
            statesCopy = new ArrayList<>(activePointerStates);
        }
        for (PointersState ps : statesCopy) {
            try {
                releasedPointers += ps.cancelAll();
            } catch (Throwable ignored) {
            }
        }
        int destroyedUhid = uhidManager.destroyAll();
        return "{\"ok\":true,\"released_pointers\":" + releasedPointers
                + ",\"released_keys\":" + releasedKeys
                + ",\"destroyed_uhid\":" + destroyedUhid + "}";
    }

    // ------------------------------------------------------------------
    // Binary Channel Auth & Framing Helpers
    // ------------------------------------------------------------------

    private LocalSocket acceptAndAuthBinaryClient(LocalServerSocket server) throws IOException {
        LocalSocket client = server.accept();
        boolean ok = false;
        try {
            int uid = client.getPeerCredentials().getUid();
            if (uid != 0 && uid != SHELL_UID) {
                return null;
            }
            client.setSoTimeout(5000);
            byte[] presented = new byte[32];
            if (!readFullyOrEof(client.getInputStream(), presented, 32)) {
                return null;
            }
            byte[] expected = authSecretBytes;
            if (expected == null || !MessageDigest.isEqual(presented, expected)) {
                return null;
            }
            client.setSoTimeout(0);
            ok = true;
            return client;
        } catch (Throwable ignored) {
            return null;
        } finally {
            if (!ok) {
                closeQuietly(client);
            }
        }
    }

    private static boolean readFullyOrEof(InputStream in, byte[] dst, int len) throws IOException {
        int off = 0;
        while (off < len) {
            int n = in.read(dst, off, len - off);
            if (n < 0) {
                return false;
            }
            off += n;
        }
        return true;
    }

    private static void putIntBE(byte[] buf, int off, int v) {
        buf[off] = (byte) (v >>> 24);
        buf[off + 1] = (byte) (v >>> 16);
        buf[off + 2] = (byte) (v >>> 8);
        buf[off + 3] = (byte) v;
    }

    private static void putLongBE(byte[] buf, int off, long v) {
        buf[off] = (byte) (v >>> 56);
        buf[off + 1] = (byte) (v >>> 48);
        buf[off + 2] = (byte) (v >>> 40);
        buf[off + 3] = (byte) (v >>> 32);
        buf[off + 4] = (byte) (v >>> 24);
        buf[off + 5] = (byte) (v >>> 16);
        buf[off + 6] = (byte) (v >>> 8);
        buf[off + 7] = (byte) v;
    }

    private static byte[] decodeHex(String hex) {
        String s = hex.trim();
        if ((s.length() & 1) != 0) {
            throw new IllegalArgumentException("Hex string length must be even");
        }
        int len = s.length() / 2;
        byte[] out = new byte[len];
        for (int i = 0; i < len; i++) {
            int hi = Character.digit(s.charAt(i * 2), 16);
            int lo = Character.digit(s.charAt(i * 2 + 1), 16);
            if (hi < 0 || lo < 0) {
                throw new IllegalArgumentException("Invalid hex character at index " + (i * 2));
            }
            out[i] = (byte) ((hi << 4) | lo);
        }
        return out;
    }

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------

    private static String decodeB64(String b64) {
        if (b64 == null || b64.isEmpty()) {
            return "";
        }
        byte[] raw = Base64.decode(b64, Base64.DEFAULT);
        return new String(raw, StandardCharsets.UTF_8);
    }

    private static String charSeqStr(CharSequence cs) {
        return cs == null ? "" : cs.toString();
    }

    private static String errJson(String code, String message) {
        return "{\"ok\":false,\"error\":" + jsonStr(code) + ",\"message\":" + jsonStr(message) + "}";
    }

    private static String jsonStr(String s) {
        if (s == null) {
            return "\"\"";
        }
        StringBuilder sb = new StringBuilder(s.length() + 2);
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\b': sb.append("\\b"); break;
                case '\f': sb.append("\\f"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
            }
        }
        sb.append('"');
        return sb.toString();
    }
}
