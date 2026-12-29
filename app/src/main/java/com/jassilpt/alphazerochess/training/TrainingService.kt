package com.jassilpt.alphazerochess.training

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import com.jassilpt.alphazerochess.MainActivity

class TrainingService : Service() {
    private var wakeLock: PowerManager.WakeLock? = null

    companion object {
        const val CHANNEL_ID = "alphazero_training_channel"
        const val NOTIF_ID = 1001
        const val ACTION_START = "ACTION_START_TRAINING"
        const val ACTION_STOP = "ACTION_STOP_TRAINING"

        fun start(ctx: Context) {
            val intent = Intent(ctx, TrainingService::class.java).apply { action = ACTION_START }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                ctx.startForegroundService(intent)
            } else {
                ctx.startService(intent)
            }
        }

        fun stop(ctx: Context) {
            val intent = Intent(ctx, TrainingService::class.java).apply { action = ACTION_STOP }
            ctx.startService(intent)
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        createChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                TrainingManager.stopTraining(this)
                releaseWakeLock()
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
                return START_NOT_STICKY
            }
            else -> {
                acquireWakeLock()
                val initial = TrainingManager.uiState.value
                startForeground(NOTIF_ID, buildNotification(initial))
                TrainingManager.startTraining(this) { state ->
                    val nm = getSystemService(NotificationManager::class.java)
                    nm?.notify(NOTIF_ID, buildNotification(state))
                }
                return START_STICKY
            }
        }
    }

    override fun onDestroy() {
        TrainingManager.stopTraining(this)
        releaseWakeLock()
        super.onDestroy()
    }

    private fun acquireWakeLock() {
        if (wakeLock?.isHeld == true) return
        val pm = getSystemService(PowerManager::class.java)
        wakeLock = pm?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "AlphaZeroChess::TrainingWakeLock")
        wakeLock?.acquire(12 * 60 * 60 * 1000L) // Up to 12h per session
    }

    private fun releaseWakeLock() {
        try {
            if (wakeLock?.isHeld == true) wakeLock?.release()
        } catch (_: Exception) {
        }
        wakeLock = null
    }

    private fun createChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(
                CHANNEL_ID,
                "AlphaZero Self-Play Training",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "Background self-play training progress"
            }
            getSystemService(NotificationManager::class.java)?.createNotificationChannel(ch)
        }
    }

    private fun buildNotification(state: TrainerUiState): Notification {
        val openIntent = Intent(this, MainActivity::class.java)
        val openPending = PendingIntent.getActivity(
            this, 0, openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val stopIntent = Intent(this, TrainingService::class.java).apply { action = ACTION_STOP }
        val stopPending = PendingIntent.getService(
            this, 1, stopIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val lossStr = if (state.lastValLoss != null && state.lastPolLoss != null) {
            String.format("%.2f", state.lastValLoss + state.lastPolLoss)
        } else "—"

        val content = "Games: ${state.totalGames} • Strength: ${state.strengthPercent.toInt()}% (Elo ~${state.estimatedElo}) • Loss: $lossStr"

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_media_play)
            .setContentTitle("AlphaZero ${state.mode.shortLabel} Training")
            .setContentText(content)
            .setOngoing(true)
            .setContentIntent(openPending)
            .addAction(android.R.drawable.ic_media_pause, "Pause", stopPending)
            .build()
    }
}
