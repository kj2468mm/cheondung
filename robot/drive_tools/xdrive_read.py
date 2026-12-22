"""Connect to one MKS XDrive Mini over USB and print its state and main settings (read only)."""
import sys
import odrive

timeout = float(sys.argv[1]) if len(sys.argv) > 1 else 20
d = odrive.find_any(timeout=timeout)
ax = d.axis0
print("serial %012X  fw %d.%d.%d  hw %d.%d-%dV" % (d.serial_number, d.fw_version_major, d.fw_version_minor, d.fw_version_revision,
                                             d.hw_version_major, d.hw_version_minor, d.hw_version_variant))
print("vbus_voltage %.2f V  user_config_loaded %s" % (d.vbus_voltage, d.user_config_loaded))
print("axis state %d  axis error 0x%X  motor error 0x%X  encoder error 0x%X  controller error 0x%X" % (
    ax.current_state, ax.error, ax.motor.error, ax.encoder.error, ax.controller.error))
print("motor calibrated %s  encoder ready %s  encoder count %s  pos_estimate %.4f" % (
    ax.motor.is_calibrated, ax.encoder.is_ready, ax.encoder.count_in_cpr, ax.encoder.pos_estimate))
c = ax.config; m = ax.motor.config; e = ax.encoder.config; k = ax.controller.config
print("can_node_id 0x%02X  baud %d" % (c.can_node_id, d.can.config.baud_rate))
print("startup: encoder_offset_calibration %s  closed_loop %s  motor_calibration %s" % (
    c.startup_encoder_offset_calibration, c.startup_closed_loop_control, c.startup_motor_calibration))
print("motor: pole_pairs %d  R %.6f  L %.3e  current_lim %.1f  range %.1f  torque_constant %.3f  pre_calibrated %s  direction %d" % (
    m.pole_pairs, m.phase_resistance, m.phase_inductance, m.current_lim, m.requested_current_range, m.torque_constant, m.pre_calibrated, m.direction))
print("encoder: mode %d  cs pin %d  cpr %d  bandwidth %.0f" % (e.mode, e.abs_spi_cs_gpio_pin, e.cpr, e.bandwidth))
print("controller: control_mode %d  input_mode %d  pos_gain %.3f  vel_gain %.5f  vel_int %.3f  vel_limit %.1f" % (
    k.control_mode, k.input_mode, k.pos_gain, k.vel_gain, k.vel_integrator_gain, k.vel_limit))
print("board: brake_resistance %.2f  uv %.1f  ov %.1f  dc_max_pos %.1f  dc_max_neg %.1f  max_regen %.1f" % (
    d.config.brake_resistance, d.config.dc_bus_undervoltage_trip_level, d.config.dc_bus_overvoltage_trip_level,
    d.config.dc_max_positive_current, d.config.dc_max_negative_current, d.config.max_regen_current))
