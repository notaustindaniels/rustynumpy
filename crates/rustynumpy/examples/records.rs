// A small table with columns of different types: a structured array. In Python:
//
//     import numpy as np
//
//     person = np.dtype([("name", "U10"), ("age", "i4"), ("weight", "f8")])
//     people = np.array([("Ann", 31, 62.5), ("Bob", 25, 81.0), ("Cy", 40, 70.2)], dtype=person)
//     people["age"] += 1
//     people["weight"][1] = 80
//     print(people[people["age"] > 30]["name"])
//     people.sort(order=["age", "name"])
//     print(people[["name", "age"]])
//     for p in people:
//         print(f"{p['name']:<8}{p['age']:4d}{p['weight']:8.1f}")
//     print(", ".join(people.dtype.names), people["weight"].mean().round(3), people.itemsize)
//     again = np.frombuffer(people.tobytes(), dtype=person)
//     assert np.array_equal(again, people)
//     print(again[0])

use np::Sort;
use rustynumpy as np;

fn main() -> np::Result<()> {
    let person = np::dtype([("name", "U10"), ("age", "i4"), ("weight", "f8")])?;
    let rows = [("Ann", 31, 62.5), ("Bob", 25, 81.0), ("Cy", 40, 70.2)];
    let mut people = np::rec::array(rows, &person)?;
    *people.field_mut("age")? += 1;
    people.field_mut("weight")?.set(1, 80)?;
    println!(
        "{}",
        people
            .get(people.field("age")?.greater(30))?
            .field("name")?
    );
    people.sort(Sort::new().order(["age", "name"]))?;
    println!("{}", people.fields(["name", "age"])?);
    for p in &people {
        let (name, age) = (
            p.field("name")?.item::<String>()?,
            p.field("age")?.item::<i32>()?,
        );
        println!("{name:<8}{age:4}{:8.1}", p.field("weight")?.item::<f64>()?);
    }
    let weight = people.field("weight")?.mean(())?;
    let names = person.names().unwrap().join(", ");
    println!("{names} {} {}", weight.round(3)?, people.itemsize());
    let bytes = people.tobytes(())?;
    let again = np::frombuffer(&bytes, &person)?;
    assert_eq!(again, people);
    println!("{}", again.get(0)?);
    Ok(())
}
