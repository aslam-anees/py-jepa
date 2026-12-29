function next = pendulum_step(state, action)
    dt = 1 / 120;
    speed = state(2) + dt * (action(1) - 9.81 * sin(state(1)));
    next = [state(1) + dt * speed, speed];
end
