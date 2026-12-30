package com.vox.assistant.ol.data

/**
 * Project-owned storage contract for offline command logs (backed by Android SQLiteOpenHelper).
 */
interface CommandLogDao {
    fun getRecentLogs(): List<CommandLogEntity>
    fun insertLog(entry: CommandLogEntity): Long
    fun clearAll()
}
