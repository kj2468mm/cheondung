"""Print the CAN settings of the connected XDrive Mini (read only)."""
import odrive

d = odrive.find_any(timeout=25)
c = d.axis0.config
print("can_encoder_rate_ms %d  can_heartbeat_rate_ms %d  can_node_id 0x%02X  extended %s  baud %d  protocol %d" % (
    c.can_encoder_rate_ms, c.can_heartbeat_rate_ms, c.can_node_id, c.can_node_id_extended,
    d.can.config.baud_rate, d.can.config.protocol))
print("vbus %.2f V  axis state %d  error 0x%X  user_config_loaded %s" % (
    d.vbus_voltage, d.axis0.current_state, d.axis0.error, d.user_config_loaded))
