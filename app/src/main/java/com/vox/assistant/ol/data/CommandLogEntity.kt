package com.vox.assistant.ol.data

data class CommandLogEntity(
    val id: Long = 0,
    val spokenPhrase: String,
    val actionTitle: String,
    val resultDetail: String,
    val distanceNote: String,
    val succeeded: Boolean,
    val timestampMillis: Long = System.currentTimeMillis()
)
